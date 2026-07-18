# Evaluation

The harness is the point of this repository. Every pipeline claim in the top-level
README must come out of `harness.py` over the frozen corpus snapshot — no number is
ever hand-written (`--write-readme` splices harness output between the README's
ablation markers).

## Golden set

- `golden_set.schema.json` — JSON Schema (draft 2020-12) for one example per JSONL line.
- `golden_set.v1.jsonl` — 27 examples (25 answerable, 2 no-answer traps), pinned to
  corpus snapshot `corpus-2026-07-19` (`data/corpus/sources.json`).

| Field | Meaning |
|---|---|
| `question` | As a trade-compliance analyst would ask it |
| `question_type` | `answerable` or `no_answer` (trap) |
| `expected_behavior` | `answer` or `refuse` |
| `expected_answer` | Reference answer, written from the instrument text; `null` for traps |
| `authoritative_source` | Act section / notification / circular grounding the label |
| `relevant_doc_ids` | Corpus doc ids (per-section for Acts) that count as retrieval hits |
| `evidence` | Verbatim supporting span from one of `relevant_doc_ids`; **verified against the corpus text by `test_golden_set.py`** (whitespace-normalised comparison) |
| `notes` | Labeling caveats — amendment-chain warnings, extraction quirks, trap rationale |

**Labeling protocol (source-first).** Read the instrument, write the label, then
author the question — never the reverse. Every answerable label carries its
`authoritative_source` and an `evidence` quote; a question without corpus evidence
cannot be committed (the test suite rejects it). Traps come in three kinds: false
premise, future/rate-dependent information, and out-of-corpus questions. Current
set is single-labeler; the path to 150 questions includes a spot-check review pass.

## Retrieval metrics (measured)

`recall@5`, `MRR` and `hit@5` are **doc-level**: the chunk ranking collapses to a
doc ranking (first chunk occurrence keeps the rank) and is scored against
`relevant_doc_ids`. Computed only for examples with a non-empty label — traps sit
out (an empty relevant set is a refusal-contract case, not a zero). Latency is
per-query retrieval wall time with models pre-loaded and a per-arm warm-up, i.e.
steady-state serving latency, not cold start.

Raw runs are committed under [`results/`](results/): `ablation-<date>.json`
(per-question detail, config, hardware) and `results.md` (rendered table).

## Refusal-aware scoring

**The problem.** Standard RAGAS-style faithfulness and answer-relevancy judge
generated answer text against retrieved context and the question. A correct
refusal produces no answer text and would score 0 — penalizing exactly the
behavior the system is designed to exhibit on trap questions, and rewarding
systems that always answer.

**Handling here (explicit, not implicit):**

1. `faithfulness` and `answer_relevancy` are computed **only** over examples where
   the system answered *and* the label is `answerable`.
2. Refusal behavior is scored separately by `score_refusals()`:
   correct refusals (refused a trap), **hallucinated answers** (answered a trap —
   the worst outcome), **false refusals** (refused an answerable question), and
   answer attempts. Refusal precision/recall are derived from these counts.
3. The ablation report shows both tables side by side, so a stage that boosts
   faithfulness by over-refusing is exposed by its false-refusal count.

Both generation metrics await the grounded-generation arm and stay
`NotImplementedError` until then.

## Running

```bash
python eval/harness.py --table-only        # table schema with placeholder cells
python eval/harness.py --run               # run the three retrieval arms, persist results/
python eval/harness.py --run --write-readme  # ...and update the README table
python eval/harness.py --run --rebuild-index # force re-chunk + re-embed first
```

The corrective-agent arm is not run (grader/rewriter pending — D-004/D-005); its
row renders as pending rather than borrowing another arm's numbers.
