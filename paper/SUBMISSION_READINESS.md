# NeurIPS 2026 ML for Systems Workshop submission readiness

## Verified venue gate

- Venue: Workshop on ML for Systems at NeurIPS 2026.
- Scope: includes systems for LLM serving, inference optimization, memory and
  compute allocation, heterogeneous accelerators, and reproducible evaluation.
- Paper type: extended abstract, up to four content pages. This draft
  intentionally uses two content pages plus references.
- References and appendices: excluded from the strict four-page content limit.
- Format: official NeurIPS 2026 LaTeX style.
- Review identity: submissions do not have to be anonymized; this draft uses
  the `sglblindworkshop` template option.
- Deadline: August 29, 2026, midnight Anywhere on Earth.
- Proceedings: no formal proceedings; accepted papers may be linked by the
  workshop and can later be submitted elsewhere.
- Submission: OpenReview group `NeurIPS.cc/2026/Workshop/MLForSys`.

Official source: <https://mlforsystems.org/call_for_papers.html>

## Current verdict

**Borderline but credible workshop submission.** The focused two-page artifact
supports a narrow systems contribution and fits the workshop. It is not yet
evidence for a general Apple Silicon inference result.

| Dimension | Score | Reason |
| --- | ---: | --- |
| Venue fit and focus | 13/15 | Directly addresses LLM serving, memory allocation, and heterogeneous accelerators. |
| Significance | 12/15 | Makes an otherwise OOM BF16 MoE usable on a 16GB Mac and exposes a measurable Pareto tradeoff. |
| Novelty and positioning | 10/15 | Integration is differentiated, but expert caching and mixed precision are prior ideas. |
| Methodological validity | 12/20 | Controlled byte budgets and interleaved A/B are sound; most results remain single-device and prompt-limited. |
| Experimental evidence | 11/20 | Real model, cache counters, memory and negative ablations; too few prompts/repeats and no standard task benchmark. |
| Clarity and claim discipline | 9/10 | Draft sharply distinguishes capacity, numerical tradeoff, and resident MLX. |
| Reproducibility and limitations | 4/5 | Code, command, versions, measurements, and negative results are public; raw run logs are not yet committed. |
| **Total** | **71/100** | Near-ready for a workshop extended abstract, exposed on evidence breadth. |

## Highest-leverage work before August 29

1. Replace the GitHub handle in `main.tex` with the publication name and the
   email associated with the author's OpenReview profile.
2. Run at least five randomized/interleaved repeats for uniform Q4 versus
   Q3-gate/up-Q4-down on three prompts; report median and IQR.
3. Expand teacher-forced quality evaluation from 135 to at least 1,000 public
   tokens, ideally WikiText-2 or a similarly traceable corpus.
4. Save raw JSON generation reports and the exact benchmark harness under
   `paper/data/`.
5. If possible, repeat the primary result on a second Apple Silicon memory tier.

The paper already states these evidence limits. Items 2--4 offer the largest
acceptance gain without expanding the system scope.
