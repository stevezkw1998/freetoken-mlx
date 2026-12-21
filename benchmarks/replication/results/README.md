# Independent 16 GiB M1 Pro replay

[eatingDream reported the measurements](https://github.com/jundot/omlx/discussions/5990#discussioncomment-20605969) and [supplied both logs with permission to archive](https://github.com/jundot/omlx/discussions/5990#discussioncomment-20606234). The original files are in the [pinned Gist revision](https://gist.github.com/eatingDream/cddd249f1c296694cd2b5d2ff97fb382/3b1f31f4f780217b80fcb64b6f624b292fa88d15). This archive preserves the exact bytes and their checksums.

From this directory, run `shasum -a 256 -c SHA256SUMS` and `python3 ../summarize.py m1-pro-three-arm-replay.jsonl`. Run the same summarizer separately on `m1-pro-three-arm-replay-fnocache.jsonl`.

## Primary comparison: F_NOCACHE off

One English prompt, same Qwen1.5-MoE-A2.7B Q4 snapshot and same 32 forced output tokens. Medians, with min–max ranges for the M1 Pro's three trials per arm:

| M1 Pro arm | Peak process footprint (GiB) | Decode (tok/s) | TTFT (s) |
|---|---:|---:|---:|
| FreeToken 55 global slots | 1.987 (1.983–2.015) | 9.246 (9.151–9.290) | 1.485 |
| FreeToken 192 global slots | 2.645 (2.643–2.646) | 9.456 (9.115–9.560) | 1.609 |
| oMLX 192 total, 8 per layer | 2.774 (2.773–2.775) | 8.692 (8.550–8.733) | 1.455 |

FreeToken 55 vs. 192: **24.9% lower process peak physical footprint, 2.2% lower decode rate** by medians. The [16 GiB M4 run](https://github.com/jundot/omlx/discussions/5990#discussioncomment-20605691) found 1.976 vs. 2.565 GiB (23.0% lower), and 7.485 vs. 7.487 tok/s, using the same replay. Compare arms within each device; do not pool or rank devices by speed.

## Separate sensitivity run

In the nine separate sensitivity trials, the switch changes only the oMLX arm. Its median decode rate was 7.369 tok/s versus 8.692 in the primary run, with 2.771 versus 2.774 GiB peak footprint. This is an observation with varying pre-run file-cache residency, not a general statement about when bypassing the file cache helps.

Both logs passed the checksum check and contain nine completed trials each, three per arm, with matching prompt IDs, 32 fixed output tokens, expected start/end slots, and no growth in swap use. Replayed tokens do not establish greedy parity or model quality. Peak process footprint is not total system RAM; MLX allocator accounting, expert-cache misses, logical shard reads, and process-attributed disk reads are distinct measures. The results cover one model, prompt and sequence, not a general engine ranking.
