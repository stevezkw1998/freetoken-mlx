"""Prepare public test inputs or layout metadata. Never fetch tensor payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from paired_protocol import DATA, SNAPSHOTS, digest, fileset, require

HUB = "https://huggingface.co/"
# (payload start offset, canonical header SHA256), in shard order.
HEADERS = {
    "q4": [
        (1026017, "33841b962c1c08ecc05176557f3e1dc0ec7d0070926ec6b59f87c7e081e5367b"),
        (638347, "b76be05205805973612eef6587ab5ede8825acbe9b9f1147bb4703c796591611"),
    ],
    "bf16": [
        (71368, "0e3c5cc23ba901579728833d27c2681e0d31f8bfc74ea0951dcbe267b4343f49"),
        (83792, "8b774b27ec2fbb6aab8e3cbd8d8c7f2383cbbb9a51c162c9910497f87ad9d9f5"),
        (83432, "a0e12ada6752eda3586f107bb3fa6145919ce77cc38f5d59353af7d5c342b4ea"),
        (84456, "1ddac17f0c8dd01e9fa8a4515a29265a0359c04981c0b51f91b65bd968f04a30"),
        (84112, "b93c0d7d74c2af783905c6636793228d11b63855466d5879d078a8ab2216d3b7"),
        (84472, "51e096e040b58e8460a19451d18abf17cfbbb9d08fdc470e7cf8eb5101ac4893"),
        (84112, "9d7541e74c084790d9f83c9b4453462682f6fb10cc21baf90685039cb1f5bc4a"),
        (816, "3b30343f8ebe3747ff0264cd06355e0c7e274d08bbd3e2243dd60f8ed28733ce"),
    ],
}


def small(path, url, expected):
    if path.exists():
        b = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as f:
            b = f.read(12 << 20)
    require(hashlib.sha256(b).hexdigest() == expected, f"wrong small file {path.name}")
    if not path.exists():
        with path.open("xb") as f:
            f.write(b)


def header(path, url, shard, offset, expected, offline=False):
    if path.exists():
        doc = json.loads(path.read_bytes())
    else:
        require(not offline, "missing header")
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{offset - 1}"})
        with urllib.request.urlopen(req, timeout=60) as f:
            require(
                f.status == 206
                and f.headers["Content-Range"]
                == f"bytes 0-{offset - 1}/{shard['bytes']}",
                "no exact HTTP range support",
            )
            b = f.read(offset)
            require(
                len(b) == offset and int.from_bytes(b[:8], "little") == offset - 8,
                "bad header length",
            )
            doc = json.loads(b[8:])
    require(digest(doc) == expected, "wrong checkpoint header")
    if not path.exists():
        with path.open("x") as f:
            json.dump(doc, f)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("quality", "silicon", "metadata", "headers"))
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    root = args.data
    root.mkdir(parents=True, exist_ok=True)
    if args.kind in ("quality", "silicon"):
        for name, (url, h) in DATA.items():
            if name.startswith("sili-") == (args.kind == "silicon"):
                small(root / name, HUB + "datasets/" + url, h)
                print("verified", name)
        return
    for weights, bounds in HEADERS.items():
        m = SNAPSHOTS[weights]["model"]
        url = HUB + m["repo"] + "/resolve/" + m["revision"] + "/"
        if args.kind == "metadata":
            directory = root / weights
            directory.mkdir(exist_ok=True)
            for name, h in fileset(weights).items():
                if not name.endswith(".safetensors"):
                    small(directory / name, url + name, h)
        else:
            directory = root / (weights + "-headers")
            directory.mkdir(exist_ok=True)
            for shard, (offset, h) in zip(m["shards"], bounds, strict=True):
                name = shard["file"]
                header(directory / (name + ".json"), url + name, shard, offset, h)
        print("verified", args.kind, weights)


if __name__ == "__main__":
    main()
