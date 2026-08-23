# FreeToken-MLX performance tuning and failure guide

This document condenses the useful results from optimizing Qwen1.5-MoE-A2.7B
on an Apple M4 with 16GB unified memory, batch size 1. It records both accepted
changes and failed experiments so later work starts from evidence rather than
repeating attractive but unproductive ideas.

## The central finding

When a checkpoint fits safely, native resident `mlx-lm` remains the fastest
path. FreeToken's value is the second branch: bounded expert offload makes a
28.6GB BF16 MoE checkpoint run where resident MLX OOMs.

For strict BF16 offload, the dominant cost is moving and reading selected
expert weights, not Python dispatch or arithmetic throughput. Kernel work can
look dramatically faster in isolation and still barely move end-to-end speed.
Large gains require reducing bytes read, which is why BF16-dense/Q4-experts is
the most credible fast offload path.

## Benchmark correctly or do not optimize

Use a controlled matrix for every claim:

- Same checkpoint, prompt, tokenizer mode, batch size, generated-token count,
  cache capacity, MLX limit, system headroom, and process topology.
- Use fresh processes and interleave A/B order (`old,new,new,old`) to reduce
  filesystem page-cache and thermal bias.
- Prefer medians or paired means; never promote a single best run.
- Record generated text, elapsed time, peak/active/cache memory, expert
  hit/miss/eviction counts, shard opens, and speculative acceptance.
- Fix the expert-cache budget when comparing compute implementations. Current
  macOS pressure otherwise changes cache capacity between runs.
- Test both short interactive output and longer decode. A policy can be neutral
  at 32 tokens and useful at 128, or the reverse.
- Treat `route_sync_ms` carefully: `indices.tolist()` is a synchronization
  boundary, so that timer includes upstream Metal work waiting to finish. It is
  not evidence that Python list conversion itself is slow.
- Require unchanged output for exact-path optimizations. If reduction order
  changes, report numerical tolerance and rerun generation because tiny logit
  changes can alter future routing and invalidate cache comparisons.

Recommended safety envelope on a 16GB Mac:

```bash
.venv/bin/ft generate \
  --backend mlx \
  --model Qwen/Qwen1.5-MoE-A2.7B \
  --prompt Hello --raw-prompt --max-tokens 32 \
  --profile performance --residency offload \
  --memory-limit-gb 10 --system-headroom-gb 3.2 \
  --quiet-cache --detailed-timing
```

The 10GB MLX ceiling is not the only guard. The residency decision must also
subtract dense/runtime weights, an optional draft model, requested system
headroom, and current macOS memory pressure before sizing the expert cache.

## Changes that earned their place

### Keep native MLX when residency is safe

Offload always adds cache and synchronization costs. The hybrid selector keeps
native MLX for checkpoints that fit and chooses FreeToken offload only when the
resident estimate or current pressure predicts OOM. This avoids turning a
capacity feature into a universal slowdown.

### Bound lazy graphs, but do not synchronize every operation

Deferring expert evaluation and evaluating every eight MoE layers improved the
BF16 performance profile from roughly 1.43 to 1.88 tok/s while keeping the
graph bounded. An unbounded 24-layer lazy graph retains evicted weights until
logits evaluation and can OOM; evaluating every layer leaves performance on the
table.

### Overlap independent shared-expert work

Once routing synchronization finishes, the shared expert is independent of
cache admission. Submitting it before safetensors lookup produced a small,
repeatable gain. Keep an off switch because overlap effectiveness depends on
MLX scheduling and workload.

### Retain parsed quantized shard mappings

Affine Q4 experts have packed weights, scales, and biases. Re-parsing shard
mappings dominated cache admission even though retaining evaluated expert
weights would violate eviction. The useful compromise is:

- retain up to eight parsed mappings for quantized checkpoints;
- remove each consumed expert array from its mapping immediately;
- keep the conservative one-shard default for pure BF16.

With a fixed 600-expert cache, this changed full-Q4 decode from about 3.6 to
5.0 tok/s and mixed BF16-dense/Q4-expert decode from 3.20 to 4.42 tok/s. Parsed
shard time fell from about 2.4 seconds to 0.24 seconds.

### Allocate expert precision by projection

Uniform Q4 is still the quality-first default, but the bank format now permits
a projection override. Using Q3 for `gate_proj` and `up_proj` while retaining
Q4 for `down_proj` reduced routed-expert storage by about 16.7%. At the same
fixed safe memory budget, the smaller rows increased cache capacity from 864
to 1,015 experts. A 128-token interleaved A/B measured:

- uniform Q4: 17.52 seconds mean, 3,489 misses, about 8.02GB peak;
- Q3-up/gate-Q4-down: 15.77 seconds mean, 2,822 misses, about 8.03GB peak;
- throughput improvement: about 11.1%.

At a fixed 864 slots over 64 tokens, the projection-mixed layout remained about
3.4% faster and reduced peak memory by about 0.62GB, separating packed-weight
cost from the extra-cache benefit. A small 135-token teacher-forced proxy gave
NLL 2.618 for BF16, 2.707 for uniform Q4, 2.725 for the projection mix, and
2.865 for uniform Q3. This is evidence for an opt-in tradeoff, not enough to
replace Q4 by default. Validate quality on the deployment corpus.

The loader verifies projection metadata against packed tensor shapes before it
sizes the cache. Budgeting uses actual uint32 row packing and affine metadata,
not a fractional bit estimate, so malformed mixed checkpoints cannot silently
over-allocate unified memory.

### Protect hot Q4 experts only after warm-up

An adaptive segmented LRU keeps a small protected segment during short output,
then grows it after four cache-sized request windows. With an 864-expert cache:

- 32-token misses changed by only one versus LRU;
- 128-token misses fell from 3,801 to 3,489 (8.2%);
- throughput improved about 4% with unchanged 8.02GB peak memory.

This policy is automatic only for quantized experts in the performance profile.
Stable mode and pure BF16 retain ordinary LRU.

### Spend genuinely safe spare memory on BF16 cache

The old BF16 performance budget used only 20% of the safe working set, leaving
several GiB idle while repeatedly paging experts from the checkpoint. Raising
the performance-profile fraction to 50%, still capped by all safety reserves,
increased a fixed-pressure cache from 121 to 304 experts:

- 32-token misses: 2,353 to 1,949;
- 128-token misses: 9,672 to 8,183;
- 128-token time: 64.59 to 62.33 seconds, about 3.6% faster;
- peak MLX memory: 5.86GB to 9.03GB under a 10GB limit.

Under real changing pressure, the same run selected 273 slots, peaked at
8.49GB, completed normally, and left the system at 68% free after exit. Stable
mode remains at 20%.

## Attractive experiments that failed

### “Faster kernel” did not mean faster inference

Changing the grouped BF16 GEMV thread layout improved the isolated real-expert
kernel from 1.534ms to 1.243ms (19%). End-to-end generation improved only about
1%, and layouts with different reduction order changed generation. A layout
that preserved exact output showed no end-to-end win. The kernel was not the
dominant wall-clock component, so the experiment was removed.

Rule: estimate the kernel's fraction of total runtime before optimizing it.
Even a perfect kernel cannot exceed Amdahl's-law headroom.

### Stacking Q4 weights to batch native quantized matmuls regressed

Combining top-4 projections reduced dispatch count but required stacking packed
weights, scales, and biases every token. The extra copies made the path about
2.7% slower and increased allocator-cache use. Fewer calls are not useful when
they add an equally large memory pass.

### A custom grouped Q4 Metal kernel was not worth shipping

The isolated experiment was at best about 1.9% faster and regressed the actual
performance path by about 4%. It was removed. A future kernel needs a cache
whose slot weights are already contiguous; assembling scattered experts at
dispatch time erases the benefit.

### Removing masks reduced graph-build time, not wall time

For one-token decode, stacking outputs directly in route order roughly halved
Python-side graph-build time. Interleaved fixed-budget inference showed no
meaningful throughput change. Optimizing a small timer is not an end-to-end
optimization.

### More parsed BF16 shards did not help

Unlike Q4, pure BF16 has fewer metadata arrays per projection. Retaining more
shard mappings increased retention without measurable throughput improvement,
so BF16 stays at one parsed shard.

### Alternative BF16 eviction policies were worse

At 300 slots, segmented LRU increased 32-token misses from 1,953 to 2,086 and
slowed inference by about 4%. Offline simulation also showed global LRU beating
per-layer LRU and LFU. Do not assume a policy that helps Q4 also helps BF16;
expert size and cache geometry change the workload.

### Previous-token route prefetch had poor precision

Only 26.5% of experts overlapped between adjacent tokens at the same layer.
Prefetching all four previous experts would make about three wrong admissions
for every useful one, polluting a capacity-constrained BF16 cache. Measure
routing persistence before implementing prediction.

### BF16 speculative decoding exposed a bad small-prefill tradeoff

The 0.5B Q4 draft helps the full-Q4 target, but the BF16 target's 2–3-token
verification chunks route many unique experts and consume draft memory that
would otherwise hold target experts. A 64-token BF16 run took 54.84 seconds,
triggered cache shrinkage, and was slower than ordinary decode. Processing each
verification token through grouped GEMV increased misses further and was also
removed.

Speculation is workload-specific. Track accepted output fraction, target calls,
cache capacity after draft reservation, and short-chunk MoE efficiency—not just
draft model speed.

### Two-bit expert quantization was fast but damaged output

Q2 reached about 6.18 tok/s in a smoke prompt but visibly degraded the sample.
Throughput without a quality evaluation is not a valid optimization. Q4 is the
recommended default until broader accuracy tests justify another format.

## Practical decision tree

1. If the complete checkpoint safely fits, use resident native MLX.
2. If BF16 does not fit and exact BF16 matters, use FreeToken offload with
   dynamic memory budgeting; expect capacity and stability, not multi-fold
   speedup.
3. If expert-only quantization is acceptable, use BF16-dense/Q4-experts. This is
   the most credible large offload gain because it reduces the dominant bytes.
4. Optimize metadata and cache misses before writing kernels.
5. Consider a fused/custom kernel only after expert cache slots are physically
   contiguous and profiling proves compute or dispatch is dominant.
6. Reject any change that wins a microbenchmark but loses interleaved
   end-to-end A/B, changes output without an explicit quality study, or consumes
   the requested system headroom.

## Highest-value future work

The next credible large step is a packed contiguous expert-slot cache coupled
to a selected-expert Metal primitive that reads Q4 weights directly, performs
in-kernel dequantization, and avoids per-token stacking. For strict BF16, likely
future gains are incremental because memory/storage bandwidth remains the hard
limit. Multi-fold strict-BF16 improvement on this hardware is not a credible
engineering target without reducing bytes, changing residency, or changing the
model's numerical representation.
