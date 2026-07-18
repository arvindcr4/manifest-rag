# Decision Log

Format per entry: context → decision → consequences. Anything that changes a row
in the README ablation table gets an entry here.

## D-001 — RAG over fine-tuning for this corpus (2026-07-18)

**Context.** The corpus is Indian customs law: CBIC issues notifications and
circulars continuously, instruments amend and supersede each other, and every
answer must carry provenance a compliance analyst can check against the
instrument itself.

**Decision.** Retrieval-augmented generation over a versioned corpus snapshot.
No fine-tuning of the base model on the corpus.

**Consequences.** (+) A legal change is a re-ingestion, not a training run.
(+) Every answer can cite the instrument. (+) Supersession lives in the data
layer, where it is inspectable and testable. (−) Retrieval quality becomes the
ceiling on system quality — which is exactly why the eval harness is the
first-class artifact. Fine-tuning would bake a stale snapshot of the law into
weights and cannot produce citations; in this domain that is disqualifying, not
merely suboptimal.

## D-002 — Hybrid retrieval + cross-encoder rerank as the default path (2026-07-18)

**Context.** Customs queries mix exact identifiers ("Notification No.
50/2017-Customs", "Section 46(3)", tariff heading 8517) with paraphrased
procedure ("how long do I have to file after the ship arrives"). Dense-only
retrieval blurs exact identifiers; BM25-only misses paraphrase.

**Decision.** BM25 + dense retrieval fused with reciprocal rank fusion, followed
by a cross-encoder reranker, as the default single-pass pipeline.

**Consequences.** Reranking adds a model call per query (latency + cost). This
is accepted on the strength of the general finding across retrieval evaluations
(BEIR-style benchmark studies and production RAG reports) that cross-encoder
reranking materially reduces retrieval failures over embedding-only pipelines.
That general finding is a reason to build the stage — it is not a result. The
claim becomes true *for this corpus* only when the ablation row shows it.

## D-003 — Cite-or-refuse generation contract (2026-07-18)

**Context.** In compliance, a confidently wrong answer (wrong duty rate, wrong
deadline, invented circular number) leads to misdeclaration, penalties and
demurrage. An honest "not found in the corpus" costs one manual lookup.

**Decision.** `GroundedAnswer` admits exactly two shapes — answer with ≥1
citation, or refusal with a reason — enforced by a pydantic validator at the
output boundary, not by prompt alone.

**Consequences.** Uncited answers are unrepresentable in the type system, so
prompt drift cannot silently reintroduce them. Refusals become a measurable
first-class outcome, which forces the golden set to contain no-answer traps and
forces the scoring to be refusal-aware (standard faithfulness metrics would
penalize correct refusals — see eval/README.md).

## D-004 — Corrective agent is an escalation, not the default (2026-07-18)

**Context.** Agentic retrieve→grade→rewrite loops improve hard queries, but if
they run on every query they multiply latency and token cost for the majority
of questions that a single hybrid+rerank pass already answers.

**Decision.** Single-pass hybrid+rerank is the default. The corrective loop
triggers only when the retrieval grader marks context insufficient, is capped
at `max_corrective_rounds`, and its terminal state is a refusal — never an
uncited answer.

**Consequences.** p95 latency and cost/query columns stay honest for the common
case; the ablation table isolates the agent's *marginal* value as its own row;
a broken grader degrades to refusals, which the refusal metrics surface, rather
than to hallucinations, which nothing would surface.

## D-005 — Golden set before pipeline (2026-07-18)

**Context.** RAG demos are easy; regressions are silent. Without a fixed labeled
set, every tweak is judged by vibes on cherry-picked queries.

**Decision.** Build and freeze the golden set — 150 questions, ~15% deliberate
no-answer traps, every answerable label carrying its `authoritative_source`,
labeled source-first — before wiring the pipeline. The seed (10 examples) is
committed at `eval/golden_set.seed.jsonl`; the harness and its metrics exist
now, while every pipeline stage still raises `NotImplementedError`.

**Consequences.** The development loop is measure → change one thing →
re-measure. README numbers can only ever come from harness output. Slower
start, honest middle.

## D-006 — Token-aware chunks with contextual headers (2026-07-18)

**Context.** A bare 512-token slice of a notification loses instrument identity;
neither retriever can tell which instrument, year or type it came from.

**Decision.** The chunker prepends a "title | type | date" header to each chunk's
indexed content, and preserves the header/body split on the `Chunk` model.

**Consequences.** Slight token overhead per chunk. Exact-quote extraction for
citations uses the body alone, so headers never contaminate quoted spans.

## D-007 — Local models over API embeddings for the retrieval stack (2026-07-19)

**Context.** The retrieval ablation needs an embedding model and a cross-encoder.
API embeddings (OpenAI, Voyage, Cohere) score higher on English retrieval
benchmarks, but every harness run would then depend on a vendor, a key, network
weather and a bill — and a number in the README that a reader cannot reproduce
without an account is a weaker claim than a smaller number anyone can reproduce
with `pip install`.

**Decision.** `sentence-transformers/all-MiniLM-L6-v2` for embeddings and
`cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking, both run locally (~175 MB
total, downloaded once). Embeddings live in a numpy array with cosine-by-matmul —
no vector DB at 390 chunks. Models are injectable (`Encoder` / `PairScorer`
callables), so tests run deterministic stand-ins and CI never downloads a model.

**Consequences.** (+) Every ablation number is reproducible from a clean checkout
at zero marginal cost, offline after first download. (+) Latency columns measure
this machine, not a vendor's queue. (−) Absolute retrieval quality is below
frontier API embeddings — acceptable because the ablation measures *deltas
between arms* on a fixed model, and the model column is itself a future ablation
axis. Swapping models is a config change (`MANIFEST_EMBEDDING_MODEL`) plus a
re-run, and any such swap ships with its own harness row per the loop rules.

## D-008 — Wayback Machine as the fetch path for pre-2019 circulars (2026-07-19)

**Context.** CBEC-era circular PDFs (the `cbec.gov.in/htdocs-cbec/...` archive)
no longer resolve after the CBIC site migration; the current site serves
circulars through a JS portal that is hostile to reproducible fetching.

**Decision.** Fetch circulars from Internet Archive Wayback snapshots of the
original CBEC URLs, recording both the original URL and the exact snapshot URL in
`data/corpus/sources.json`. Scanned PDFs whose OCR output fails a manual quality
check are excluded and recorded in the manifest with the reason (38/2016 and
17/2017 in the current snapshot) — an honest gap beats corrupted text, and no
golden-set question may reference an excluded instrument.

**Consequences.** (+) Anyone can re-fetch the exact bytes this corpus was built
from. (+) The manifest keeps the paper trail from README table cell back to
government-published PDF. (−) Coverage is bounded by what the Archive crawled;
newer circulars will need the CBIC portal or taxinformation.cbic.gov.in and may
force a different fetch path per year-range.
