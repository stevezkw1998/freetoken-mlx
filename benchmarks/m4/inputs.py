"""Verify raw prompt serialization and token IDs without starting a model."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

from tokenizers import Tokenizer

from protocol import MODELS, PROMPTS, ROOT, SETTINGS, manifest, sha256, snapshot_path

sys.path.insert(0, str(ROOT / "python"))


def inputs():
    records = {}
    for group in MODELS:
        model = manifest(group)
        tokenizer = Tokenizer.from_file(str(snapshot_path(group) / "tokenizer.json"))
        prompts = {}
        for key, prompt in PROMPTS.items():
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            prompts[key] = {
                "prompt_sha256": sha256(prompt.encode("utf-8")),
                "prompt_ids": ids,
                "prompt_ids_sha256": sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")),
            }
        records[group] = {"model": model, "prompts": prompts}
    if records["bf16"]["prompts"] != records["q4"]["prompts"]:
        raise ValueError("raw tokenizer inputs differ")
    return {"check": "offline tokenizer.json only", "tokenizers": version("tokenizers"),
            "settings": SETTINGS, "snapshots": records}


if __name__ == "__main__":
    data = inputs()
    with Path(sys.argv[1]).open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")
