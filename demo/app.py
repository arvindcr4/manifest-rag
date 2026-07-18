"""Gradio demo: the manifest-rag retrieval pipeline, live.

Retrieval-only, by design: this demo runs the measured hybrid pipeline
(dense + BM25 -> RRF fusion -> cross-encoder rerank) over the frozen corpus
snapshot and shows the top retrieved sections. Grounded, cite-or-refuse
generation is the next milestone and is NOT part of this demo — no LLM is
called, no answer is synthesized, and nothing here needs an API key.

Runs both from the repo (``python demo/app.py``) and as a Hugging Face Space
(``app.py`` at the Space root, with ``src/`` and ``data/corpus/`` alongside).
Indexes are rebuilt from the committed corpus at startup (390 chunks).
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _find(relative: str) -> Path:
    """Resolve a repo path from either the Space root or the demo/ subdir."""
    for base in (_HERE, _HERE.parent):
        candidate = base / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"cannot locate {relative!r} next to {_HERE}")


sys.path.insert(0, str(_find("src")))

import gradio as gr  # noqa: E402

from manifest_rag.ingest.chunker import TokenAwareChunker  # noqa: E402
from manifest_rag.ingest.loaders import load_corpus  # noqa: E402
from manifest_rag.models import RetrievedChunk  # noqa: E402
from manifest_rag.retrieval.bm25 import BM25Retriever  # noqa: E402
from manifest_rag.retrieval.dense import DenseRetriever  # noqa: E402
from manifest_rag.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from manifest_rag.retrieval.rerank import CrossEncoderReranker  # noqa: E402

# Mirrors the defaults in manifest_rag.config (not imported: the demo needs no
# generation settings and must not suggest an LLM is involved).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_MAX_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64
RETRIEVAL_TOP_K = 20
RERANK_TOP_K = 5
RRF_K = 60
EXCERPT_CHARS = 600

CORPUS_DIR = _find("data/corpus")
INDEX_DIR = _HERE / ".demo-index"

GITHUB_URL = "https://github.com/arvindcr4/manifest-rag"


def build_pipeline():
    """Corpus -> chunks -> dense + BM25 indexes + warmed reranker (startup)."""
    chunker = TokenAwareChunker(CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS)
    chunks = [chunk for doc in load_corpus(CORPUS_DIR) for chunk in chunker.chunk(doc)]
    n_docs = len({chunk.doc_id for chunk in chunks})
    print(f"indexing {len(chunks)} chunks from {n_docs} documents ...", file=sys.stderr)
    dense = DenseRetriever(EMBEDDING_MODEL, INDEX_DIR)
    bm25 = BM25Retriever(INDEX_DIR)
    dense.index(chunks)
    bm25.index(chunks)
    reranker = CrossEncoderReranker(RERANKER_MODEL)
    reranker.rerank("warm-up: customs duty", dense.search("customs duty", top_k=2), top_k=1)
    return dense, bm25, reranker, n_docs, len(chunks)


DENSE, BM25, RERANKER, N_DOCS, N_CHUNKS = build_pipeline()


def retrieve(query: str, top_k: int = RERANK_TOP_K) -> list[tuple[RetrievedChunk, str]]:
    """The measured hybrid+rerank arm; returns (hit, which-retrievers-found-it)."""
    dense_hits = DENSE.search(query, top_k=RETRIEVAL_TOP_K)
    bm25_hits = BM25.search(query, top_k=RETRIEVAL_TOP_K)
    by_id = {hit.chunk.chunk_id: hit for hit in [*dense_hits, *bm25_hits]}
    fused = reciprocal_rank_fusion(
        [[h.chunk.chunk_id for h in dense_hits], [h.chunk.chunk_id for h in bm25_hits]],
        k=RRF_K,
    )
    candidates = [by_id[chunk_id] for chunk_id, _ in fused[:RETRIEVAL_TOP_K]]
    reranked = RERANKER.rerank(query, candidates, top_k=top_k)
    dense_ids = {h.chunk.chunk_id for h in dense_hits}
    bm25_ids = {h.chunk.chunk_id for h in bm25_hits}
    annotated = []
    for hit in reranked:
        sources = [
            name
            for name, ids in (("dense", dense_ids), ("bm25", bm25_ids))
            if hit.chunk.chunk_id in ids
        ]
        annotated.append((hit, " + ".join(sources)))
    return annotated


def _excerpt(body: str, limit: int = EXCERPT_CHARS) -> str:
    text = " ".join(body.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def search(query: str) -> str:
    query = (query or "").strip()
    if not query:
        return "*Type a question about the Customs Act, the Tariff Act, or the circulars.*"
    lines = []
    for rank, (hit, sources) in enumerate(retrieve(query), start=1):
        chunk = hit.chunk
        title = chunk.header.split(" | ")[0] if chunk.header else chunk.doc_id
        lines.append(
            f"### {rank}. {title}\n"
            f"`{chunk.doc_id}` · chunk `{chunk.chunk_id}` · "
            f"cross-encoder score **{hit.score:.2f}** · surfaced by *{sources}*\n\n"
            f"> {_excerpt(chunk.body)}\n"
        )
    lines.append(
        "\n---\n*These are retrieved sections, not an answer. Grounded cite-or-refuse "
        f"generation is the next milestone — see the [roadmap]({GITHUB_URL}#status-limitations-roadmap). "
        "Not legal advice.*"
    )
    return "\n".join(lines)


DESCRIPTION = f"""
# manifest-rag — hybrid retrieval demo

Search a frozen snapshot of **Indian customs & trade law** — the Customs Act 1962
(per-section), the Customs Tariff Act 1975, and 6 CBEC circulars
({N_DOCS} documents → {N_CHUNKS} chunks) — with the pipeline measured in the repo's
ablation: **dense ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2))
+ BM25, fused with reciprocal rank fusion, reranked by a
[cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)**.
All models run locally on this Space's CPU; no API keys, no external calls.

> **Retrieval-only demo — honestly.** Generation is *not* implemented: nothing here
> writes an answer. The next milestone is grounded generation under a hard
> **cite-or-refuse** contract. On the golden set's 25 answerable questions this arm
> measures **MRR 0.883** vs 0.666 dense-only — the measured ablation, golden set and
> harness live at [github.com/arvindcr4/manifest-rag]({GITHUB_URL}).
"""

EXAMPLES = [
    "What is the time limit for presenting a bill of entry after a vessel arrives?",
    "Within what period must a claim for refund of customs duty be made?",
    "Which circular governs self-sealing of export containers?",
    "Who is eligible for deferred payment of import duty?",
    "What safeguard duty applies under the Customs Tariff Act?",
]

with gr.Blocks(title="manifest-rag — retrieval demo") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        query_box = gr.Textbox(
            label="Query",
            placeholder="e.g. time limit for filing a bill of entry",
            scale=4,
            autofocus=True,
        )
        submit = gr.Button("Retrieve", variant="primary", scale=1)
    results = gr.Markdown(label="Top-5 retrieved sections")
    gr.Examples(examples=EXAMPLES, inputs=query_box)
    query_box.submit(search, inputs=query_box, outputs=results)
    submit.click(search, inputs=query_box, outputs=results)

if __name__ == "__main__":
    demo.launch()
