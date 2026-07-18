"""Round-trip tests for the retrieval stack with injected (deterministic) models.

The real sentence-transformers models are exercised by the eval harness run
(eval/results/); unit tests inject deterministic encoders/scorers so CI needs
no model download and stays fast.
"""

import numpy as np
import pytest

from manifest_rag.models import Chunk, RetrievedChunk
from manifest_rag.retrieval.bm25 import BM25Retriever, tokenize
from manifest_rag.retrieval.dense import DenseRetriever
from manifest_rag.retrieval.rerank import CrossEncoderReranker

CHUNKS = [
    Chunk(chunk_id="a:0", doc_id="a", index=0, header="Refunds", body="refund of duty one year"),
    Chunk(chunk_id="b:0", doc_id="b", index=0, header="Drawback", body="drawback on re-export"),
    Chunk(chunk_id="c:0", doc_id="c", index=0, header="Warehouse", body="warehoused goods period"),
]

_VOCAB = sorted({token for chunk in CHUNKS for token in tokenize(chunk.content)})


def bag_of_words_encoder(texts):
    """Deterministic stand-in embedding: term-count vector over the fixture vocab."""
    rows = []
    for text in texts:
        tokens = tokenize(text)
        rows.append([float(tokens.count(term)) for term in _VOCAB])
    return np.asarray(rows)


def test_dense_index_round_trip_persists_and_ranks(tmp_path) -> None:
    indexer = DenseRetriever("stub-model", tmp_path, encoder=bag_of_words_encoder)
    indexer.index(CHUNKS)
    assert (tmp_path / "dense_embeddings.npy").exists()
    assert (tmp_path / "dense_chunks.jsonl").exists()

    # a fresh instance must load the persisted index from disk
    searcher = DenseRetriever("stub-model", tmp_path, encoder=bag_of_words_encoder)
    results = searcher.search("refund of duty", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "a:0"
    assert results[0].retriever == "dense"
    assert results[0].score > results[1].score
    # round trip preserved chunk content exactly
    assert results[0].chunk.body == "refund of duty one year"


def test_dense_search_without_index_raises(tmp_path) -> None:
    retriever = DenseRetriever("stub-model", tmp_path, encoder=bag_of_words_encoder)
    with pytest.raises(FileNotFoundError):
        retriever.search("anything")


def test_dense_rejects_empty_chunk_list(tmp_path) -> None:
    retriever = DenseRetriever("stub-model", tmp_path, encoder=bag_of_words_encoder)
    with pytest.raises(ValueError):
        retriever.index([])


def test_bm25_round_trip_ranks_exact_identifiers(tmp_path) -> None:
    BM25Retriever(tmp_path).index(CHUNKS)
    searcher = BM25Retriever(tmp_path)
    results = searcher.search("drawback re-export", top_k=3)
    assert results[0].chunk.chunk_id == "b:0"
    assert results[0].retriever == "bm25"


def test_bm25_tokenizer_splits_instrument_identifiers() -> None:
    expected = ["notification", "no", "50", "2017", "customs"]
    assert tokenize("Notification No. 50/2017-Customs") == expected


def test_cross_encoder_reranker_orders_by_injected_scores() -> None:
    candidates = [
        RetrievedChunk(chunk=chunk, score=0.0, retriever="fused") for chunk in CHUNKS
    ]
    scorer = lambda pairs: [len(passage) % 7 * 1.0 for _, passage in pairs]  # noqa: E731
    expected = sorted(
        candidates,
        key=lambda c: (-(len(c.chunk.content) % 7), c.chunk.chunk_id),
    )[:2]
    reranked = CrossEncoderReranker("stub-model", scorer=scorer).rerank("q", candidates, top_k=2)
    assert [r.chunk.chunk_id for r in reranked] == [c.chunk.chunk_id for c in expected]
    assert all(r.retriever == "rerank" for r in reranked)


def test_reranker_empty_candidates() -> None:
    assert CrossEncoderReranker("stub-model").rerank("q", [], top_k=5) == []
