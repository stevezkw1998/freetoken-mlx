# FreeToken-MLX two-page research note

This directory contains the NeurIPS 2026 ML for Systems Workshop submission
draft, a concise Markdown research note, and the evidence manifest.

- `main.tex`: canonical three-content-page workshop manuscript in the official
  NeurIPS 2026 format (`sglblindworkshop`) with anonymized author metadata;
  references follow the body.
- `references.bib`: references used by the workshop manuscript.
- `SUBMISSION_READINESS.md`: verified venue gate, review rubric, and remaining
  high-leverage work.
- `SHORT_PAPER.md`: compact two-page-style project brief.
- `data/measurements.json`: machine-readable measurements and scope limits.
- `bench_memory_curve.py`: safety-gated, fresh-process cache-budget sweep.
- `plot_memory_curve.py`: deterministic vector-figure renderer.
- `data/memory_curve_cooled_runs.json`: all 15 runs used by Figure 1.
- `data/memory_curve_summary.json`: derived medians, ranges, peaks, and misses.
- `data/memory_curve_sustained_load_runs.json`: preserved rejected protocol;
  sustained execution showed large time drift and is not used for paper claims.
- `figures/memory_throughput_curve.pdf`: vector source for Figure 1.
- `../output/pdf/freetoken_mlx_ml4sys2026.pdf`: rendered submission draft.

Build with Tectonic; the script downloads the workshop-linked official NeurIPS
2026 style into a temporary directory and does not vendor or modify it:

```bash
bash paper/build.sh
```

Reproduce the memory sweep while preserving 3.2GB of system headroom:

```bash
.venv/bin/python paper/bench_memory_curve.py \
  --model ./Qwen1.5-MoE-A2.7B-BF16-Q4Experts \
  --budgets-gb 0.25 0.50 0.75 1.00 1.25 \
  --repeats 3 --max-tokens 64 \
  --initial-cooldown-seconds 120 --cooldown-seconds 45
```

The runner aborts before starting a point if macOS reports less than 35% free
memory. Figure 1 reports every throughput observation and the median; its claim
is deliberately limited because the three-run ranges overlap.

The draft is intentionally framed as a preliminary single-device systems
study. Before submission, expand quality evaluation beyond the included
135-token proxy.
