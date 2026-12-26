# FreeToken-metal vs FreeToken-MLX on M4 · Qwen1.5-MoE BF16 expert replay

**On an Apple M4 with 16 GiB of unified memory, single-expert loading took about
20% less time with FreeToken-MLX on repeated requests.** In the four-expert
replay with computation, the ordinary path's paired median advantage fell to
4.0% at 8 slots and 1.8% at 24 slots. The official path won all four pairs
in the 24-slot all-hit control.

We replayed the same Qwen1.5-MoE-A2.7B BF16 layer-zero weights, routes,
activations and cache capacities through [FreeToken-metal v0.0.2](https://github.com/FlashML-org/FreeToken-metal/tree/2569f221843762823a22cc1395446f097780d09a)
and [FreeToken-MLX 03453699](https://github.com/stevezkw1998/freetoken-mlx/tree/0345369929c71efba59c0de81039bf97cbf75137).
Both engines are unmodified. The official registry rejects this complete
architecture. The measurements cover the routed expert component only.
They establish neither full-model TTFT nor generated-token throughput.

## Main result

The primary replay used three 32-position traces, 96 positions per process,
four independent process pairs per condition, and 8 or 24 retained expert slots. The
reported difference is the median of paired per-process ratios, where a
negative value means FreeToken-MLX took less time.

| Path | Slots | Cache state | FreeToken-metal | FreeToken-MLX | Paired difference | MLX faster |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ordinary | 8 | Empty | 5.047 ms/position | 4.995 ms/position | −0.4% [−2.5%, +3.7%] | 2/4 |
| Ordinary | 8 | Same-trace repeat | 5.040 ms/position | 4.855 ms/position | **−4.0% [−7.2%, −1.4%]** | 4/4 |
| Ordinary | 24 | Empty | 4.230 ms/position | 4.203 ms/position | −1.1% [−4.4%, +0.7%] | 2/4 |
| Ordinary | 24 | Same-trace repeat | 3.752 ms/position | 3.685 ms/position | −1.8% [−6.5%, +1.3%] | 2/4 |
| Grouped GEMV | 8 | Empty | 4.889 ms/position | 4.693 ms/position | **−4.0% [−6.7%, −3.1%]** | 4/4 |
| Grouped GEMV | 8 | Same-trace repeat | 4.820 ms/position | 4.559 ms/position | **−6.2% [−14.3%, −2.8%]** | 4/4 |

Each bracket shows the four paired differences’ minimum and maximum. The
grouped rows use a separately rerun FreeToken-metal baseline. Ordinary and
grouped rows are separate time blocks, so their difference is not a standalone
kernel-gain estimate. Four independent process pairs per condition make these
descriptive observations without a significance estimate.

## Cache and control results

The engines use different batching and LRU update rules. FreeToken-metal
identifies the hits in a four-expert request before evicting, while the MLX
paths update LRU one expert at a time. The requested expert IDs were identical,
and the reconstructed hit counts matched the engine records. For the ordinary
path, the 8-slot empty and repeat runs recorded 59/53 and 61/54 hits, while the
24-slot runs recorded 154/149 and 176/170 hits for metal and MLX respectively.
The load-time comparison includes these hit-pattern differences and does not
serve as a single-miss disk-throughput measurement.

The serial English control removes this batching difference. On repeated
single-expert requests, MLX was 20.3% lower at 8 slots and 19.8% lower at 24
slots, with all four pairs lower in each condition. The result changes when
computation or full hits dominate. At 24 slots, a repeated four-expert group
was 1.121 ms/position for metal and 1.369 for MLX, and a short all-hit English
trace was 1.308 and 1.932 respectively. The shifted-hotspot control was also
close at 8 slots, 2.408 versus 2.414 ms/position, while metal was lower at 24
slots, 1.352 versus 1.959. These controls are included to retain contrary
results.

## Memory and I/O boundaries

The 24-slot ordinary group had a median process-lifetime physical peak of
814.7 MiB for metal and 575.5 MiB for MLX. Darwin peak RSS was 531.0 and
555.0 MiB, while the MLX allocator peak was 396.5 and 412.8 MiB. These are
different peak scopes and must not be added or treated as one memory metric.
The physical peak includes engine, staging, and runtime effects, so it does
not establish a layer-scaled full-model result.

All measured weight pages were resident before the timed windows. The related
pages were 100% resident before and after the formal windows, and attributed
`ri_diskio_bytesread` increased by zero during them. This experiment did not
clear the system cache, so it does not measure cold SSD behavior or prove that
the physical device performed no I/O outside the timed windows.

The two engines can produce small BF16 rounding differences. Across computed
tracks, the maximum relative L2 difference was 0.5433% and the maximum
absolute difference was 0.001953125. These are component diagnostics, not a
claim of full-model numerical equivalence or generation-quality equivalence.

## Reproduce and inspect

See the original Chinese protocol in
[`PROTOCOL.md`](PROTOCOL.md), frozen metadata in [`freeze.json`](freeze.json),
the verified CSV results under [`results/`](results/), raw traces under
[`raw/`](raw/), evidence under [`evidence/`](evidence/), and the verifier in
[`analyze.py`](analyze.py). See [Mac setup and rerun instructions](REPRODUCE.md) and [data terms](NOTICE.md).

The public archive contains raw timings, hit counts, route IDs, and hashes of
derived vectors. It contains no activation vectors or output vectors. Offline
verification rechecks timing, hit, and hash references plus the recorded
numerical diagnostics. Recomputing vector errors requires the local checkpoint
and an on-device rerun. The archive contains no hidden-vector contents.

From this directory, run the offline checks with Python 3.9+ and its standard library.

```sh
python3 -B -S analyze.py --verify
python3 -B -S -m unittest discover -s tests -q
```

[Summary CSV](results/summary.csv) · [Individual pairs](results/pairs.csv) · [Per-process memory](results/workers.csv) · [First-position sensitivity](results/real96.csv)
