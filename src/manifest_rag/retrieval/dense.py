"""Dense (embedding) retrieval over the chunk index."""

from collections.abc import Iterable
from pathlib import Path

from manifest_rag.models import Chunk, RetrievedChunk


class DenseRetriever:
    """Bi-encoder retrieval: chunks embedded once at ingest, queries at request time.

    Planned implementation: sentence-transformers embeddings persisted as a
    numpy inner-product index under ``index_dir``. The heavy import happens
    lazily inside methods so the package imports without torch installed.
    """

    name = "dense"

    def __init__(self, model_name: str, index_dir: Path) -> None:
        self._model_name = model_name
        self._index_dir = index_dir

    def index(self, chunks: Iterable[Chunk]) -> None:
        """Embed ``chunk.content`` for each chunk and persist vectors + ids. Pending."""
        raise NotImplementedError("dense indexing pending")

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Embed the query and return ``top_k`` chunks by inner product. Pending."""
        raise NotImplementedError("dense search pending")
