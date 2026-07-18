"""Lexical retrieval via Okapi BM25 (rank-bm25).

Exists because customs queries are full of exact identifiers — "Notification
No. 50/2017-Customs", "Section 46(3)", tariff headings like "8517" — that
dense embeddings blur but lexical match nails.
"""

from collections.abc import Iterable
from pathlib import Path

from manifest_rag.models import Chunk, RetrievedChunk


class BM25Retriever:
    """Okapi BM25 over chunk contents; index persisted under ``index_dir``."""

    name = "bm25"

    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir

    def index(self, chunks: Iterable[Chunk]) -> None:
        """Tokenize ``chunk.content`` and build/persist the BM25 index. Pending."""
        raise NotImplementedError("bm25 indexing pending")

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Score the query against the index and return ``top_k`` chunks. Pending."""
        raise NotImplementedError("bm25 search pending")
