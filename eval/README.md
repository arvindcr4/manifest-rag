# Evaluation

The harness is the point of this repository. Every pipeline claim in the top-level
README must come out of `harness.py` over a frozen corpus snapshot — no number is
ever hand-written.

## Golden set

- `golden_set.schema.json` — JSON Schema (draft 2020-12) for one example per JSONL line.
- `golden_set.seed.jsonl` — 10 committed seed examples (8 answerable, 2 no-answer traps).

| Field | Meaning |
|---|---|
| `question` | As a trade-compliance analyst would ask it |
| `question_type` | `answerable` or `no_answer` (trap) |
| `expected_behavior` | `answer` or `refuse` |
| `expected_answer` | Reference answer, written from the instrument text; `null` for traps |
| `authoritative_source` | Act section / notification / circular grounding the label |
| `relevant_doc_ids` | Corpus doc ids that count as retrieval hits; filled when a corpus snapshot is frozen (empty in the seed) |
| `notes` | Labeling caveats — e.g. amendment-chain warnings, trap rationale |

**Labeling protocol (source-first).** Read the instrument, write the label, then
author the question — never the reverse. Every answerable label carries its
`authoritative_source`. Target: **150 questions** with ~15% no-answer traps of
three kinds: false premise ("which circular abolished X" when none did),
future/rate-dependent information, and out-of-corpus questions. Seed labels are
single-labeler; the 150-question set gets a spot-check review pass before any
ablation row is published.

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

## Retrieval metrics

`recall@5` and `MRR` over `relevant_doc_ids`, computed only for examples with a
non-empty label (an empty relevant set is a labeling gap, not a zero score).

## Running

```bash
python eval/harness.py --table-only   # table schema with placeholder cells
```

A full run requires the pipeline stages to be wired (`run_stage` currently raises
`NotImplementedError` by design — see docs/DECISIONS.md D-005: the eval set exists
before the pipeline).
