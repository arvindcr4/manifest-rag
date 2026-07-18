# Ablation run — 2026-07-19

Corpus snapshot: `corpus-2026-07-19` · 278 documents / 390 chunks · golden set `golden_set.v1.jsonl` (25 answerable scored, 2 traps excluded from retrieval metrics).

Hardware: Apple M4 Pro, 24 GB RAM (macOS); local models via sentence-transformers (CPU/MPS). Latency is per-query retrieval wall time with models pre-loaded (steady-state serving, not cold start).

| Configuration | recall@5 | MRR | hit@5 | Faithfulness | Answer relevancy | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|
| dense-only (baseline) | 1.000 | 0.666 | 1.000 | — (to be measured) | — (to be measured) | 8 | 10 |
| + BM25 / RRF fusion | 1.000 | 0.873 | 1.000 | — (to be measured) | — (to be measured) | 4 | 5 |
| + cross-encoder rerank | 1.000 | 0.883 | 1.000 | — (to be measured) | — (to be measured) | 88 | 91 |
| + corrective agent | — (pending) | — (pending) | — (pending) | — (pending) | — (pending) | — (pending) | — (pending) |

Raw per-question output: [`ablation-2026-07-19.json`](ablation-2026-07-19.json). Generation columns stay unmeasured until the grounded-generation arm lands; the corrective-agent arm is pending (grader/rewriter unimplemented).
