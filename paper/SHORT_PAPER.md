# FreeToken-MLX: Memory-Bounded MoE Inference on Apple Silicon

**stevezkw — Independent Researcher**

## Abstract

Mixture-of-Experts (MoE) models activate few parameters per token but retain a
large expert pool that can exceed edge-device memory. FreeToken addresses this
problem on CUDA systems with a shared expert cache and adaptive heterogeneous
execution. We present FreeToken-MLX, a minimal Apple Silicon backend that keeps
FreeToken's real cross-layer expert bank, cache admission, eviction, and
offload path while executing selected experts with MLX. The backend chooses
resident MLX when safe and bounded offload otherwise. It also introduces a
FreeToken-specific checkpoint format that preserves dense, router, and shared
weights in BF16 while quantizing routed experts, including projection-aware
precision. On one 16GB Apple M4, stock BF16 MLX failed before token generation,
whereas bounded BF16 offload generated at 1.88 token/s. Expert-only Q4 reached
4.49 token/s at 7.93GB peak. An experimental Q3 gate/up and Q4 down layout
improved a controlled 128-token Q4 baseline by 11.1% at equal memory. Results
are a single-device systems study, not a general quality or hardware claim.

## 1. Introduction

Sparse MoE activation reduces arithmetic per token but not the storage needed
for all routed experts. This mismatch is central to edge inference: a model can
be computationally practical while its checkpoint is too large to remain in
accelerator memory. FreeToken treats expert residency as a shared, elastic
resource across layers and serves misses through a heterogeneous execution
path. Its published system targets NVIDIA consumer hardware and CUDA.

Apple Silicon presents a different constraint. CPU and GPU operations share
unified memory under MLX, so there is no discrete VRAM/DRAM placement boundary;
nevertheless, materializing a complete model can exceed the safe working set
and terminate other applications or the inference process. Native resident MLX
is preferable when a checkpoint fits, while a larger BF16 MoE requires bounded
materialization of only the selected experts.

FreeToken-MLX contributes: (1) a real backend inside the official FreeToken
source tree that reuses the expert bank, cache, miss, and eviction path; (2) an
adaptive residency and memory-budget policy for shared-memory systems; and (3)
expert-only and projection-aware affine quantization that couples reduced
expert bytes with a larger safe cache. The goal is a memory-throughput Pareto
path, not universal superiority over resident MLX.

## 2. System Design

Dense attention, router, and shared-expert tensors stay resident as ordinary
MLX arrays. Routed expert tensors remain independent safetensors entries
addressed by `(layer, expert)`. After the router selects four experts, the
FreeToken cache records hits and materializes only misses; eviction releases
evaluated arrays while parsed quantized shard mappings may remain cached. MLX
performs the selected affine quantized matrix multiplications. Periodic graph
evaluation bounds lazy references that would otherwise keep evicted weights
alive.

Before model construction, the hybrid selector estimates resident peak memory
from target and optional draft checkpoints. It compares that estimate with the
MLX working-set limit, physical memory minus requested system headroom, and
current macOS memory pressure. If residency is unsafe, the expert-cache budget
subtracts dense/shared weights, runtime reserve, headroom, and the draft model.
The performance profile can spend otherwise idle safe memory but never exceed
these bounds.

The converter processes the BF16 checkpoint shard by shard. Uniform Q4 is the
default. The experimental projection layout uses Q3 for `gate_proj` and
`up_proj` and Q4 for `down_proj`; this reduces routed-expert storage by about
16.7%. Metadata records each projection's bit width. The loader verifies dtype
and packed tensor shape before sizing the cache, and its budget accounts for
actual uint32 row rounding plus affine scales and biases.

## 3. Evaluation

We evaluated Qwen1.5-MoE-A2.7B at batch size one on an Apple M4 with 16GB
unified memory, Python 3.12, and MLX-LM 0.31.3. Generation was greedy with the
raw prompt `Hello`. Runs used a 10GB MLX limit and, in controlled experiments,
3.2GB system headroom. Reported MLX peak memory does not measure every macOS
allocation and should be interpreted as an engine metric.

Stock `mlx-lm` attempted to materialize the BF16 checkpoint, reported a 28.63GB
peak, and failed before token one. FreeToken BF16 offload completed at 1.88
token/s with 5.83GB peak. Keeping dense/shared/router weights in BF16 while
quantizing only routed experts to Q4 reached 4.49 token/s with 7.93GB peak,
2.39x the measured BF16 offload rate. This is not a like-for-like numerical
comparison: Q4 changes expert weights and therefore represents a deployment
tradeoff.

A controlled Q4 cache sweep used five budgets, three fresh processes per point,
rotating order, 45-second cooldowns, and a 3.2GB headroom reserve. Increasing
resident expert slots from 55 to 275 raised peak MLX memory from 5.33GB to
6.42GB and reduced 64-token misses from 6,240 to 4,283 (31.4%). Median
throughput rose from 3.02 to 3.16 token/s (4.5%), but run ranges overlapped, so
the evidence supports a robust miss-memory tradeoff and only a modest
throughput trend.

For the projection-aware experiment, we fixed simulated available pressure and
interleaved process order Q4, mixed, mixed, Q4. Both configurations received
the same expert-cache byte budget. Over 128 generated tokens, uniform Q4 used
864 slots, incurred 3,489 misses, and averaged 17.52 seconds (7.31 token/s).
The Q3-gate/up-Q4-down layout used 1,015 slots, incurred 2,822 misses, and
averaged 15.77 seconds (8.12 token/s), an 11.1% throughput improvement at the
same approximately 8.03GB peak. With both layouts forced to 864 slots over 64
tokens, mixed precision remained 3.4% faster and reduced peak memory by about
0.62GB, separating lower packed-weight cost from extra-cache benefit.

A 135-token teacher-forced proxy produced NLL 2.618 for BF16, 2.707 for Q4,
2.725 for projection-aware precision, and 2.865 for uniform Q3. This small,
constructed sample only rejects obvious degradation; it does not establish
task accuracy or general quality preservation. Uniform Q4 therefore remains
the default.

## 4. Limitations and Conclusion

The present evidence covers one model, one M4 machine, batch size one, short
greedy decoding, and a small quality proxy. Filesystem cache state, Metal graph
warm-up, and system pressure can affect absolute timing. Native resident MLX
remains the preferred path when a checkpoint safely fits, and strict BF16
offload remains bandwidth-bound. Broader claims require multiple Apple chips,
models, prompts, repeated-run uncertainty, and standard task evaluation.

Within this scope, FreeToken-MLX demonstrates that FreeToken's expert-bank
abstraction transfers to unified-memory Apple hardware without becoming an
independent inference framework. Bounded offload turns an otherwise failing
BF16 request into usable inference, while expert-only and projection-aware
precision improve the measured memory-throughput frontier. Code, commands,
negative results, and machine-readable measurements are released with the
artifact.

## References

1. S. Yang et al. *FreeToken: Efficient Edge-Native MoE Serving with
   Bandwidth-Adaptive Execution.* arXiv:2608.16157, 2026.
2. A. Hannun, J. Digani, A. Katharopoulos, and R. Collobert. *MLX: Efficient
   and Flexible Machine Learning on Apple Silicon.* Software, 2023.
3. L. Xue et al. *MoE-Infinity: Efficient MoE Inference on Personal Machines
   with Sparsity-Aware Expert Cache.* arXiv:2401.14361, 2024.
4. A. Eliseev and D. Mazur. *Fast Inference of Mixture-of-Experts Language
   Models with Offloading.* arXiv:2312.17238, 2023.
5. P. Tang et al. *HOBBIT: A Mixed Precision Expert Offloading System for Fast
   MoE Inference.* arXiv:2411.01433, 2024.
6. Qwen Team. *Qwen1.5-MoE-A2.7B Model Card.* Hugging Face, 2024.
