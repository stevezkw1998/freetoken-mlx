"""Small, offline verifiers for the published M4 Q4 traces."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import struct
from typing import Any

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parents[1]
REVISION = "11aaad5b454a361ae33f19fb47b72bc74b3c3b55"
TRACE_FILES = {"en": "02-q4-offload-en.json", "zh": "q4-offload-zh.json", "code": "q4-offload-code.json"}
PROMPTS = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
INPUTS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
Q4 = INPUTS["snapshots"]["q4"]


def ids_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_trace(key: str) -> dict[str, Any]:
    """Load and strictly validate one of the three successful 32-token traces."""
    if key not in TRACE_FILES:
        raise KeyError(key)
    record = json.loads((HERE / "raw" / TRACE_FILES[key]).read_text(encoding="utf-8"))
    if record.get("status") != "ok" or record.get("prompt") != key or record.get("group") != "q4":
        raise ValueError("trace is not a successful q4 record")
    try:
        datetime.fromisoformat(record["started_utc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid started_utc") from exc
    events = {e["event"]: e for e in record["trial"]["events"]}
    expected = INPUTS["snapshots"]["q4"]["prompts"][key]
    inp, done = events["input"], events["done"]
    if inp.get("prompt_ids") != expected["prompt_ids"] or inp.get("prompt_ids_sha256") != ids_hash(expected["prompt_ids"]):
        raise ValueError("prompt ids mismatch")
    prompt_digest = hashlib.sha256(PROMPTS[key].encode("utf-8")).hexdigest()
    if inp.get("prompt_sha256") != prompt_digest or record.get("prompt_sha256") != prompt_digest:
        raise ValueError("prompt hash mismatch")
    tokens = [e["token_id"] for e in record["trial"]["events"] if e.get("event") == "token"]
    offsets = [e["offset_ns"] for e in record["trial"]["events"] if e.get("event") == "token"]
    token_ids = done.get("token_ids")
    if token_ids != tokens or done.get("offsets_ns") != offsets or len(token_ids) != 32:
        raise ValueError("token trace length or event mismatch")
    if done.get("generated_tokens") != 32 or done.get("token_ids_sha256") != ids_hash(token_ids):
        raise ValueError("token hash or length mismatch")
    if not offsets or offsets[0] <= 0 or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("timestamps are not strictly increasing")
    return {"prompt_ids": expected["prompt_ids"], "token_ids": token_ids,
            "prompt_ids_sha256": ids_hash(expected["prompt_ids"]),
            "token_ids_sha256": ids_hash(token_ids),
            "prompt_sha256": expected["prompt_sha256"],
            "source_sha256": _sha(HERE / "raw" / TRACE_FILES[key])}


def _header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 64 * 1024 * 1024:
            raise ValueError("safetensors header too large")
        return json.loads(f.read(size))


def validate_checkpoint(path: Path) -> dict[str, Any]:
    """Validate the local Q4 snapshot without reading tensor payloads."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError("checkpoint is not a directory")
    for name, digest in Q4["model"]["files_sha256"].items():
        p = path / name
        if not p.is_file() or _sha(p) != digest:
            raise ValueError(f"file hash mismatch: {name}")
    if path.name != REVISION:
        raise ValueError("checkpoint revision mismatch")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    for key, prompt in PROMPTS.items():
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        ref = Q4["prompts"][key]
        if ids != ref["prompt_ids"] or ids_hash(ids) != ref["prompt_ids_sha256"]:
            raise ValueError(f"tokenizer mismatch: {key}")
    tensors: dict[str, dict[str, Any]] = {}
    if {p.name for p in path.glob("model*.safetensors")} != {s["file"] for s in Q4["model"]["shards"]}:
        raise ValueError("unexpected shards")
    for shard in Q4["model"]["shards"]:
        p = path / shard["file"]
        if not p.is_symlink() or p.stat().st_size != shard["bytes"]:
            raise ValueError(f"shard size/link mismatch: {shard['file']}")
        target = p.resolve()
        if target.name != shard["hf_blob_id"]:
            raise ValueError(f"HF blob mismatch: {shard['file']}")
        tensors.update(_header(p))
    projections = {"gate_proj": (1408, 2048), "up_proj": (1408, 2048), "down_proj": (2048, 1408)}
    expert_sizes = []
    for layer in range(24):
        for expert in range(60):
            total = 0
            for projection, (out, inn) in projections.items():
                stem = f"model.layers.{layer}.mlp.experts.{expert}.{projection}"
                group = (inn + 63) // 64
                expected = {stem + ".weight": ("U32", [out, (inn + 7) // 8]),
                            stem + ".scales": ("F16", [out, group]),
                            stem + ".biases": ("F16", [out, group])}
                for name, (dtype, shape) in expected.items():
                    meta = tensors.get(name)
                    if not meta or meta.get("dtype") != dtype or meta.get("shape") != shape:
                        raise ValueError(f"projection header mismatch: {name}")
                    lo, hi = meta["data_offsets"]
                    if hi - lo != shape[0] * shape[1] * (4 if dtype == "U32" else 2):
                        raise ValueError("inconsistent tensor size")
                    total += hi - lo
            expert_sizes.append(total)
    if len(set(expert_sizes)) != 1 or expert_sizes[0] != 4_866_048:
        raise ValueError("non-uniform expert bytes")
    expert_bytes = expert_sizes[0]
    return {"expert_bytes": expert_bytes, "budget_bytes": 55 * expert_bytes,
            "revision": REVISION, "tokenizer_sha256": _sha(path / "tokenizer.json")}
