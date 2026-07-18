# Architecture

manifest-rag is built eval-first: the golden set and harness exist before the
pipeline, and every component below has to justify itself as a row in the README
ablation table.

## Components

```mermaid
flowchart TD
    subgraph ingest["Ingest (offline)"]
        SRC["CBIC PDFs / HTML<br/>(notifications, circulars, tariff schedules)"] --> LD["Loaders<br/>ingest/loaders.py"]
        LD --> CH["Token-aware chunker + contextual headers<br/>ingest/chunker.py"]
        CH --> BI[("BM25 index")]
        CH --> DI[("Dense index")]
    end

    subgraph query["Query (online)"]
        API["FastAPI /query<br/>api.py"] --> DR["Dense retriever<br/>retrieval/dense.py"]
        API --> BR["BM25 retriever<br/>retrieval/bm25.py"]
        DI --> DR
        BI --> BR
        DR --> FU["RRF fusion<br/>retrieval/fusion.py"]
        BR --> FU
        FU --> RE["Cross-encoder rerank<br/>retrieval/rerank.py"]
        RE --> GR{"Grade: context sufficient?<br/>agent/corrective.py"}
        GR -->|yes| GEN["Grounded generation<br/>generation/grounded.py"]
        GR -->|"no — rounds left"| RW["Query rewrite"]
        RW --> DR
        RW --> BR
        GR -->|"no — rounds exhausted"| REF["Refusal + reason"]
        GEN --> ANS["Answer + citations"]
        GEN --> REF
    end
```

## Data flow: ingest

1. **Fetch (offline, outside the package).** Public PDFs are retrieved (India
   Code for the Acts; Wayback snapshots of cbec.gov.in for pre-2019 circulars),
   text-extracted, cleaned, and committed under `data/corpus/` with full
   provenance in `sources.json`. Scanned PDFs whose OCR falls below the quality
   bar are **quarantined** — recorded in the manifest as excluded, never
   ingested.
2. **Loaders** (`ingest/loaders.py`) turn corpus files into `Document`s.
   Circulars load whole; Acts are split into one Document **per section**
   (`customs-act-1962:s46`) by a lexical heading matcher filtered by
   section-number *monotonicity* (statute sections strictly increase; footnotes,
   TOC entries and quoted material restart numbering and are rejected).
   Retrieval labels pin to sections — a whole-act Document would make recall@k
   meaninglessly easy.
3. **Chunker** produces token-budgeted, overlapping chunks; each chunk carries a
   contextual header ("title | type | date") so both retrievers see instrument
   provenance inside the indexed text.
4. Chunks are indexed twice: **BM25** (lexical — exact identifiers like
   "Notification No. 50/2017-Customs") and **dense** (embeddings — paraphrase,
   L2-normalised vectors in a numpy array; cosine search is a matrix-vector
   product — no vector DB at this scale).
5. The corpus is a **versioned snapshot** (`corpus-2026-07-19`); golden-set
   `relevant_doc_ids` and `evidence` spans pin to it so retrieval metrics are
   reproducible and every evidence quote is verifiable by test.

## Data flow: query

1. `POST /query` fans the question out to BM25 and dense retrieval (top 20 each).
2. Rankings are fused with **reciprocal rank fusion** (k=60).
3. A **cross-encoder** reranks the fused pool down to the top 5.
4. The **retrieval grader** checks sufficiency:
   - sufficient → **grounded generation** under the cite-or-refuse contract;
   - insufficient with rounds remaining → **query rewrite** targeting the graded
     gaps, back to step 1 (bounded by `max_corrective_rounds`);
   - insufficient with rounds exhausted → **refusal with a reason**.
5. The response is always a `GroundedAnswer`: cited answer or reasoned refusal.
   There is no third shape; the pydantic validator makes uncited answers
   unrepresentable.

## The eval-first development loop

```mermaid
flowchart LR
    GS["Freeze corpus snapshot<br/>+ golden set"] --> RUN["eval/harness.py<br/>over stage configs"]
    RUN --> TAB["Ablation row<br/>(recall@5, MRR, faithfulness,<br/>relevancy, p95, cost)"]
    TAB --> CHG["Change ONE<br/>pipeline variable"]
    CHG --> RUN
```

Rules of the loop:

- a pipeline change ships only together with its harness row;
- README table cells come from harness output, never by hand;
- refusal behavior is scored explicitly (eval/README.md), so "safer" can never
  silently mean "refuses everything".

## Module map

| Path | Responsibility | Status |
|---|---|---|
| `data/corpus/` | frozen corpus snapshot + `sources.json` provenance manifest | committed (`corpus-2026-07-19`) |
| `src/manifest_rag/config.py` | pydantic-settings runtime config | implemented |
| `src/manifest_rag/models.py` | Document / Chunk / RetrievedChunk domain models | implemented |
| `src/manifest_rag/ingest/loaders.py` | corpus text/HTML → per-section Documents | **implemented + tested** |
| `src/manifest_rag/ingest/chunker.py` | token-aware chunking + contextual headers | implemented |
| `src/manifest_rag/retrieval/bm25.py` | lexical retrieval (exact identifiers) | **implemented + tested** |
| `src/manifest_rag/retrieval/dense.py` | embedding retrieval (numpy cosine index) | **implemented + tested** |
| `src/manifest_rag/retrieval/fusion.py` | reciprocal rank fusion | implemented |
| `src/manifest_rag/retrieval/rerank.py` | cross-encoder rerank | **implemented + tested** |
| `src/manifest_rag/generation/grounded.py` | cite-or-refuse contract + generator | contract implemented; LLM call pending |
| `src/manifest_rag/agent/corrective.py` | grade → rewrite escalation loop | routing implemented; grader/rewriter pending |
| `src/manifest_rag/api.py` | FastAPI surface (`/query`, `/health`) | skeleton (`/query` returns 501) |
| `eval/harness.py` | golden set, metrics, stage runners, ablation table + README writer | **implemented; retrieval arms measured** (`eval/results/`) |
| `eval/golden_set.v1.jsonl` | 27 labeled questions pinned to the snapshot, evidence-verified | committed |
