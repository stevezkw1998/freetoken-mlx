# FreeToken-MLX two-page research note

This directory contains the NeurIPS 2026 ML for Systems Workshop submission
draft, a concise Markdown research note, and the evidence manifest.

- `main.tex`: canonical two-content-page workshop manuscript in the official
  NeurIPS 2026 format (`sglblindworkshop`); references follow separately.
- `references.bib`: references used by the workshop manuscript.
- `SUBMISSION_READINESS.md`: verified venue gate, review rubric, and remaining
  high-leverage work.
- `SHORT_PAPER.md`: compact two-page-style project brief.
- `data/measurements.json`: machine-readable measurements and scope limits.
- `../output/pdf/freetoken_mlx_ml4sys2026.pdf`: rendered submission draft.

Build with Tectonic; the script downloads the workshop-linked official NeurIPS
2026 style into a temporary directory and does not vendor or modify it:

```bash
bash paper/build.sh
```

The draft is intentionally framed as a preliminary single-device systems
study. Before submission, replace the GitHub author handle with the publication
name and expand quality evaluation beyond the included 135-token proxy.
