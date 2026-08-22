# FreeToken-MLX

Minimal Apple Silicon proof of concept for **one model family only**: BF16/FP16
`Qwen/Qwen1.5-MoE-A2.7B` (`model_type=qwen2_moe`). It uses `mlx-lm` generation,
detaches packed expert tensors from the resident model, evaluates experts on first
route, and retains them in a per-layer LRU cache.

## Run

The fully local, download-free PoC command is:

```bash
PYTHONPATH=src python3 -m freetoken_mlx.cli --demo
```

It streams generated demo text and reports cache hits/misses/evictions plus tok/s
and peak RSS. This validates the control plane; it is not model inference.

Requires macOS on Apple Silicon, Python 3.10+, enough disk for the model, and a
Hugging Face connection on first run. The single command below installs and runs
generation, streams text, then prints peak MLX/RSS memory, tok/s, and cache counters:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && freetoken-mlx --prompt "Hello" --max-tokens 32 --expert-cache 4
```

Subsequent runs reuse the Hugging Face disk cache. `--expert-cache N` is the number
of evaluated experts retained per MoE layer. Miss/load/eviction counters in the
final JSON make streaming and LRU behavior observable. Use `--json` for benchmark
automation (generated-token throughput includes cold expert I/O).

## Test

Core tests are offline and do not require MLX or a model download:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## PoC boundary and caveats

- No CUDA/Triton port, custom Metal kernel, multi-model support, distributed mode,
  FP8, or FP4.
- Only unquantized Qwen2-MoE-style MLX/Hugging Face weights are accepted. Expert
  tensors remain lazily backed by the downloaded safetensors; dense weights remain
  resident. Actual I/O granularity is ultimately controlled by MLX's lazy evaluator.
- The implementation synchronizes once per routing step to discover expert IDs and
  favors inspectability over maximum throughput. Peak RSS uses macOS `ru_maxrss`.
- Model weights retain their upstream license. Repository code is MIT licensed.

## Verification status

The local demo, offline tests, MLX imports, and a synthetic two-expert MLX forward
were verified on Apple Silicon. A real-model smoke was attempted on 2026-08-22 and
stopped after roughly one minute (about 780 MB downloaded) because the unquantized
multi-shard checkpoint made completion unreasonable for this initialization run.
The Hugging Face cache is resumable; rerun the real command above to continue.

Therefore real Qwen text generation, end-to-end peak RAM, and real tok/s remain
unverified. The next step is simply to let the checkpoint finish downloading and
run `freetoken-mlx --max-tokens 1 --json`; if MLX evaluates packed source tensors
at shard rather than expert granularity, add an offline prepare step that writes
one safetensors file per `(layer, expert)` before changing any model scope.
