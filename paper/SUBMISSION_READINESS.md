# NeurIPS 2026 ML for Systems Workshop submission readiness

## Verified venue gate

- Venue: Workshop on ML for Systems at NeurIPS 2026.
- Scope: includes systems for LLM serving, inference optimization, memory and
  compute allocation, heterogeneous accelerators, and reproducible evaluation.
- Paper type: extended abstract, up to four content pages. This draft uses
  three content pages plus references so both system and evaluation figures
  remain visible.
- References and appendices: excluded from the strict four-page content limit.
- Format: official NeurIPS 2026 LaTeX style.
- Review identity: submissions do not have to be anonymized; this draft keeps
  the official `sglblindworkshop` layout while removing author metadata.
- Deadline: August 29, 2026, midnight Anywhere on Earth.
- Proceedings: no formal proceedings; accepted papers may be linked by the
  workshop and can later be submitted elsewhere.
- Submission: OpenReview group `NeurIPS.cc/2026/Workshop/MLForSys`.

Official source: <https://mlforsystems.org/call_for_papers.html>

## Current verdict

**Near-ready workshop submission.** The focused three-page artifact supports a
narrow systems contribution and fits the workshop. It is not yet evidence for
a general Apple Silicon inference result.

| Dimension | Score | Reason |
| --- | ---: | --- |
| Venue fit and focus | 13/15 | Directly addresses LLM serving, memory allocation, and heterogeneous accelerators. |
| Significance | 12/15 | Makes an otherwise OOM BF16 MoE usable on a 16GB Mac and exposes a measurable Pareto tradeoff. |
| Novelty and positioning | 10/15 | Integration is differentiated, but expert caching and mixed precision are prior ideas. |
| Methodological validity | 14/20 | Adds a safety-gated rotating cache sweep with fresh processes, cooldowns, all observations, and bounded claims; still single-device and prompt-limited. |
| Experimental evidence | 12/20 | Real model, memory curve, cache counters, and negative ablations; only three cooled repeats, one prompt, and no standard task benchmark. |
| Clarity and claim discipline | 9/10 | Draft sharply distinguishes capacity, numerical tradeoff, and resident MLX. |
| Reproducibility and limitations | 5/5 | Exact harness, raw reports, derived summary, plotting code, commands, versions, and rejected sustained-load protocol are public. |
| **Total** | **75/100** | Near-ready for a workshop extended abstract, exposed on evidence breadth. |

## Highest-leverage work before August 29

1. Expand the cooled cache sweep and projection A/B to at least five repeats on
   three prompts; report median and IQR.
2. Expand teacher-forced quality evaluation from 135 to at least 1,000 public
   tokens, ideally WikiText-2 or a similarly traceable corpus.
3. If possible, repeat the primary result on a second Apple Silicon memory tier.

The paper already states these evidence limits. Items 1--2 offer the largest
acceptance gain without expanding the system scope.
