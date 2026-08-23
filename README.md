<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo-light.svg">
    <img alt="FreeToken" src="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo.svg" width=65%>
  </picture>
</div>

<p align="center">
| <a href="https://www.flashml.ai/"><b>Download</b></a> | <a href="https://arxiv.org/abs/2608.16157"><b>Paper</b></a> | <a href="https://join.slack.com/t/flashml/shared_invite/zt-3zpdh5j10-9dwTXrgLiqpVxizhA9KVbA"><b>Developer Slack</b></a> | <a href="https://discord.gg/xzwSnMdsX"><b>Community Discord</b></a> | <a href="https://github.com/FlashML-org/FreeToken/blob/main/assets/freetoken-wechatgroup.png"><b>Community WeChat</b></a> |
</p>


Unlock datacenter-class intelligence on the hardware you already own — Run 290B+ frontier MoE models locally on your gaming PC at blistering interactive speeds.

## About

FreeToken is an edge-native Mixture-of-Experts (MoE) serving engine designed for running frontier-scale open-weight models on personal and consumer hardware. It treats heterogeneous edge resources—GPUs, CPUs, host memory, and interconnects—as a unified, elastic inference platform. Its core features include:  

- **Fast Edge-Native Runtime**: Provides efficient MoE serving with bandwidth-adaptive CPU–GPU co-execution ($q^\star$ policy), full-layer double-buffered prefill streaming, global LRU expert caching, graph-compatible execution, and the FTW fast weight format.  
- **Semantic-Aware Caching**: Features semantic anchor checkpoints for recurrent state and KV caches, allowing agentic context edits (e.g., tool calls, thinking blocks) to avoid redundant context recomputation.  
- **Elastic Memory Management**: Supports dynamic, runtime VRAM re-allocation between expert caches and KV memory without engine restarts or weight reloading.  
- **Broad MoE & Ecosystem Support**: Supports frontier open-weight MoE models (e.g., DeepSeek-V4-Flash, Qwen3.6-35B-A3B, GLM-5.2) across various parameter scales and quantization formats (e.g., MXFP4, NVFP4, FP8, BF16), with Anthropic/OpenAI-compatible APIs for seamless integration with real-world coding and tool-calling agents (e.g., Codex, Claude Code, OpenCode, OpenClaw, DeepSeek Harness). 
- **Diverse Consumer Hardware**: Scales across consumer laptops, gaming desktops, and workstation GPUs, with native support for NVIDIA RTX 30, RTX 40, and RTX 50 series GPUs.  

## Getting Started

### Desktop app

Download FreeToken for Windows or Linux at [flashml.ai](https://www.flashml.ai/). It sets the engine up for you and gives you a GUI for running models, chatting, and tuning the engine.

<div align="center">
  <img alt="FreeToken Desktop" src="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/desktop-console.png" width=92%>
</div>

### CLI

Install FreeToken with [uv](https://docs.astral.sh/uv/) (recommended) or pip:

```bash
uv pip install "freetoken[accel]"
```

Or build from source:

```bash
git clone https://github.com/FlashML-org/FreeToken.git && cd FreeToken
uv venv && source .venv/bin/activate
uv pip install -e ".[accel]"
```

For More details:

- [Install FreeToken](https://github.com/FlashML-org/FreeToken/blob/main/docs/install.md)
- [Quick start](https://github.com/FlashML-org/FreeToken/blob/main/docs/quickstart.md)
- [Supported models](https://github.com/FlashML-org/FreeToken/blob/main/docs/models.md)
- [CLI reference](https://github.com/FlashML-org/FreeToken/blob/main/docs/cli.md)

### Minimal MLX backend (Apple Silicon)

The first MLX backend supports only `Qwen/Qwen1.5-MoE-A2.7B`, batch size 1, and
local generation. Dense Qwen operations use MLX; routed experts are detached
from the model and served through FreeToken's unified cross-layer expert bank
and LRU offload cache. Each selected expert is materialized on a cache miss and
computed by MLX. Cache hit, miss, and eviction events are written to stderr.

```bash
uv venv --python 3.12 --seed && uv pip install -e '.[mlx]' && .venv/bin/ft generate --backend mlx --model Qwen/Qwen1.5-MoE-A2.7B --prompt 'Hello' --raw-prompt --max-tokens 1 --batch-size 1 --moe-cache-size 4
```

This path does not build or import the CUDA extensions on macOS. A small cache
such as 4 is recommended on 16 GiB Macs and makes eviction easy to observe.
By default FreeToken caps MLX at 90% of Metal's recommended working set and
limits the allocator's free-buffer cache to 256 MiB, leaving macOS and other
applications headroom. Use `--memory-limit-gb` to lower the cap further.

Residency is adaptive by default. Before loading weights, FreeToken estimates
the native mlx-lm peak from the target and optional draft checkpoints, reserves
2GB for macOS and other processes, checks MLX's recommended working set, and
queries current macOS memory pressure. It uses native resident mlx-lm when all
budgets are safe and switches to the real FreeToken expert bank/offload path
otherwise. The JSON report records the selected path, budgets, estimate, and
reason under `residency`. Use `--system-headroom-gb` to reserve more memory, or
`--residency resident|offload` to override the decision for measurement and
debugging. Mixed expert-only checkpoints always select FreeToken offload. When
speculative decoding is enabled, the resident draft is deducted from the expert
cache budget; FreeToken refuses to start if the requested headroom cannot be kept.

For longer generations, `--profile performance` uses a benchmarked larger
expert cache, evaluates the MLX graph every eight MoE layers, lets decode
materialize expert weights in that bounded graph, and dispatches the selected
top-4 experts through MLX's installed BF16 GEMV template. It also submits the
independent shared expert before CPU cache admission, overlapping its Metal
compute with safetensors lookup on misses. On an M4 16GB, Qwen1.5-MoE-A2.7B
BF16 generated 32 tokens at 1.88 tok/s versus 1.43 tok/s for the stable profile,
with identical output and a 5.83GB MLX peak. In an interleaved same-session A/B,
shared-expert overlap reduced the 32-token median from 17.56 to 17.01 seconds;
a 64-token pair took 34.45 versus 33.95 seconds. Pass `--no-async-overlap` or
`--no-grouped-gemv` to isolate either optimization:

```bash
.venv/bin/ft generate --backend mlx --model Qwen/Qwen1.5-MoE-A2.7B --prompt Hello --raw-prompt --max-tokens 32 --profile performance --quiet-cache
```

To profile the real offload path without adding synchronization points, append
`--detailed-timing`. The JSON report separates shard opens, cache admission,
Python graph construction, explicit evaluations, and router synchronization.
`route_sync_ms` includes the dependent MLX graph completed before expert IDs
can be read on the CPU; it is not merely the cost of converting four indices.

MLX affine-quantized checkpoints are also served through the same FreeToken
expert bank and cache. Packed weights, scales, and biases are loaded only for
selected experts; the JSON report identifies the format in
`expert_quantization`. On the same M4 16GB, the 4-bit checkpoint below generated
32 tokens at 4.35 tok/s (7.35 seconds), versus 1.88 tok/s for BF16. Its 5.71GB
peak included 1,286 real cache misses and 439 evictions:

```bash
.venv/bin/ft generate --backend mlx --model mlx-community/Qwen1.5-MoE-A2.7B-4bit --prompt Hello --raw-prompt --max-tokens 32 --profile performance --residency offload --quiet-cache
```

Speculative decoding is opt-in because it trades memory for speed and depends
on target/draft agreement. FreeToken checks that both tokenizers have identical
token IDs before generation. With the matching Qwen1.5 0.5B draft and the
default two-token proposal, 64-token interleaved A/B runs on the test M4
improved from a 12.77-second baseline to 11.45 seconds (about 11.5%); 57.8% of
output tokens came from the draft. Peak MLX memory rose from 5.71GB to 6.31GB.
Short 8-token generation was slower, so do not enable this for very short
replies:

```bash
.venv/bin/ft generate --backend mlx --model mlx-community/Qwen1.5-MoE-A2.7B-4bit --draft-model mlx-community/Qwen1.5-0.5B-4bit --num-draft-tokens 2 --prompt Hello --raw-prompt --max-tokens 64 --profile performance --residency offload --quiet-cache
```

A grouped quantized-expert experiment was rejected rather than shipped as a
claimed optimization: dynamically stacking the four cached packed rows for
MLX `gather_qmm` increased the 32-token median from 7.08 to 7.92 seconds. A
future custom packed layout would need cache slots that are already contiguous;
rewriting a Metal kernel is not justified by the current evidence.

#### BF16 dense + quantized routed experts

FreeToken can preserve the dense, attention, router, and shared-expert BF16
weights while quantizing only the routed expert bank. This mixed checkpoint is
specific to the FreeToken bank contract (`freetoken_expert_quantization` in
`config.json`) and is created shard-by-shard, so the original 28.6GB checkpoint
never has to be resident as one MLX model during conversion. The full conversion
used a measured 5.03GB MLX peak on the test machine:

```bash
.venv/bin/ft mlx-quantize-experts --model Qwen/Qwen1.5-MoE-A2.7B --output ./Qwen1.5-MoE-A2.7B-BF16-Q4Experts --bits 4 --group-size 64
.venv/bin/ft generate --backend mlx --model ./Qwen1.5-MoE-A2.7B-BF16-Q4Experts --prompt Hello --raw-prompt --max-tokens 32 --profile performance --quiet-cache
```

On the M4 16GB test machine, stock mlx-lm loaded the BF16 checkpoint with a
reported 28.63GB peak but failed with a Metal out-of-memory error before its
first generated token. FreeToken's unquantized BF16 offload path generated at
1.88 tok/s. The mixed BF16-dense/Q4-expert checkpoint generated 32 tokens at
4.49 tok/s (three-process median) with a 7.93GB peak: about 2.39x the FreeToken
BF16 throughput, while stock mlx-lm could not complete the same BF16-model
request. Expert quantization changes model numerics, so deployments must
evaluate quality on their own workload; 4-bit is the recommended default. A
2-bit experiment reached 6.18 tok/s but visibly damaged the single-prompt sample
output and is not recommended. These smoke tests are not a systematic quality
evaluation.

## Citation

If you use FreeToken for your research, please cite our [paper](https://arxiv.org/abs/2608.16157):

```bibtex
@article{yang2026freetoken,
  title={FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution},
  author={Yang, Shuo and Fan, Xiaoze and Pan, Melissa and Xi, Haocheng and Wang, Zhe and Sun, Shanlin and Keutzer, Kurt and Han, Song and Zaharia, Matei and Xu, Chenfeng and Stoica, Ion},
  journal={arXiv preprint arXiv:2608.16157},
  year={2026}
}
```

## Acknowledgment

FreeToken was deeply inspired by [mini-sglang](https://github.com/sgl-project/mini-sglang), and
learned the design and reused code from the following projects:
[SGLang](https://github.com/sgl-project/sglang),
[vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[LightLLM](https://github.com/ModelTC/lightllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

[Apache License 2.0](https://github.com/FlashML-org/FreeToken/blob/main/LICENSE).
