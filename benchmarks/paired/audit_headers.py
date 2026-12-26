"""Check real public header ranges with upstream code. No weights or timings."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from paired_protocol import EXPERT, SNAPSHOTS, check_source, fileset, require, sha
from prepare_inputs import HEADERS, header
from stream_adapter import index_rows


def materialize(data, weights, folder):
    """Recreate header bytes in temporary files without any tensor payloads."""
    model = SNAPSHOTS[weights]["model"]
    meta = data / weights
    for name in ("config.json", "model.safetensors.index.json"):
        require(sha(meta / name) == fileset(weights)[name], "wrong metadata")
        (folder / name).write_bytes((meta / name).read_bytes())
    names = json.loads((meta / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    locations, sizes = {}, {}
    for shard, (offset, h) in zip(model["shards"], HEADERS[weights], strict=True):
        name = shard["file"]
        doc = header(
            data / (weights + "-headers") / (name + ".json"),
            None,
            shard,
            offset,
            h,
            offline=True,
        )
        b = (
            json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
            .encode()
            .ljust(offset - 8)
        )
        require(len(b) == offset - 8, "header padding")
        (folder / name).write_bytes(len(b).to_bytes(8, "little") + b)
        sizes[name] = shard["bytes"]
        for key, rec in doc.items():
            if key == "__metadata__":
                continue
            start, end = rec["data_offsets"]
            require(
                key not in locations
                and names[key] == name
                and 0 <= start < end <= sizes[name] - offset,
                "bad tensor index",
            )
            locations[key] = (name, offset + start, end - start)
    require(set(names) == set(locations), "missing tensors")
    return locations, sizes


def audit(args, weights, folder, metal, stream, vlm, rapid):
    loc, sizes = materialize(args.data, weights, folder)
    routed = {k: v for k, v in loc.items() if ".experts." in k}
    layout = vlm.plan(loc)
    require(
        layout["layers"] == list(range(24))
        and {
            key
            for layer in layout["experts"].values()
            for dest, key, mode in layer
            if mode is None and dest
        }
        == set(routed),
        "MLX-VLM plan missed routed leaves",
    )
    parts = ("weight", "scales", "biases") if weights == "q4" else ("weight",)
    index = metal._index_checkpoint(folder)
    require(set(routed) <= set(index), "vLLM-Metal missing routed data")
    pools = None
    rapid_names = set()
    if weights == "q4":
        from rapid_mlx import offset_reader

        weight_map = offset_reader._load_weight_map(folder)
        shard_headers = {}
        for layer in range(24):
            for expert in range(rapid.num_experts):
                for projection in rapid.sub_projections:
                    for component in rapid.tensor_components:
                        name = rapid.tensor_template.tensor_name(
                            layer, projection, component, expert
                        )
                        file = offset_reader._resolve_shard_path(
                            folder, name, weight_map=weight_map
                        )
                        if file not in shard_headers:
                            shard_headers[file] = offset_reader._read_header(file)
                        doc, offset = shard_headers[file]
                        start, end = doc[name]["data_offsets"]
                        require(
                            (file.name, offset + start, end - start) == routed[name],
                            "Rapid-MLX offset or shard drift",
                        )
                        rapid_names.add(name)
        require(rapid_names == set(routed), "Rapid-MLX missing experts")
        original = stream.SafetensorsIndex(str(folder))
        require(not original._switch, "unexpected native switch layout")
        cfg = json.loads((folder / "config.json").read_bytes())
        pools = index_rows(original, cfg, header_sizes=sizes)
    compared, adjacency = set(), Counter()
    for i in range(24):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.{i}.mlp"
            path = f"{prefix}.switch_mlp.{proj}"
            for part in parts:
                info = metal._expert_array(index, path, part, 60)
                require(len(info.ranges) == 60, "incomplete projection")
                last = None
                for j, r in enumerate(info.ranges):
                    leaf = f"{prefix}.experts.{j}.{proj}.{part}"
                    actual = loc[leaf]
                    require(
                        (r.path.name, r.offset, r.nbytes) == actual,
                        "vLLM byte span mismatch",
                    )
                    if pools:
                        tensor = pools.switch_triples(i)[proj][part]
                        file, offset, size = tensor.expert_range(j)
                        require(
                            (Path(file).name, offset, size) == actual,
                            "pool byte span mismatch",
                        )
                    if last:
                        adjacency["all"] += 1
                        adjacency["cross_file"] += int(last[0] != actual[0])
                        adjacency["adjacent"] += int(
                            last[0] == actual[0] and last[1] + last[2] == actual[1]
                        )
                    last = actual
                    compared.add(leaf)
    require(
        compared == set(routed)
        and sum(x[2] for x in routed.values()) == 1440 * EXPERT[weights],
        "incomplete checkpoint coverage",
    )
    return {
        "revision": SNAPSHOTS[weights]["model"]["revision"],
        "shards": len(sizes),
        "tensor_leaves": len(loc),
        "routed_bytes": sum(x[2] for x in routed.values()),
        "routed_leaves": len(routed),
        "numbered_experts": 1440,
        "layer_projection_stacks": 72,
        "vllm_metal_ranges_checked": len(compared),
        "mlx_vlm_plan_keys": len(routed),
        "rapid_direct_ranges_checked": len(rapid_names) or None,
        "streamlx_adapted_ranges_checked": len(compared) if pools else None,
        "consecutive_id_pairs": dict(adjacency),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "metal", "streamlx", "vlm", "rapid"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    pins = {
        k: check_source(k, getattr(args, k))
        for k in ("metal", "streamlx", "vlm", "rapid")
    }
    from component import metal_functions
    from engines import rapid_modules

    metal_functions(args.metal.resolve())
    from vllm_metal import safetensors_offload

    sys.path.insert(0, str(args.streamlx.resolve()))
    from streamlx import stindex

    require(
        Path(stindex.__file__).resolve().parent == args.streamlx.resolve() / "streamlx",
        "wrong StreamLX import",
    )
    s = importlib.util.spec_from_file_location(
        "vlm_layout", args.vlm / "mlx_vlm/moe_offload.py"
    )
    vlm = importlib.util.module_from_spec(s)
    s.loader.exec_module(vlm)
    _, rapid = rapid_modules(args.rapid)
    result = {"scope": "layout-only", "sources": pins}
    for weights in HEADERS:
        with tempfile.TemporaryDirectory() as root:
            result[weights] = audit(
                args, weights, Path(root), safetensors_offload, stindex, vlm, rapid
            )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
