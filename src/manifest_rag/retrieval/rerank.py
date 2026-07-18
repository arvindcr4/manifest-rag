"""Cross-encoder reranking of fused retrieval candidates."""

from collections.abc import Sequence

from manifest_rag.models import RetrievedChunk


class CrossEncoderReranker:
    """Score (query, chunk.content) pairs with a cross-encoder; keep the top few.

    Planned implementation: sentence-transformers ``CrossEncoder`` loaded
    lazily inside ``rerank`` so torch stays optional at package-import time.
    """

    name = "rerank"

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return ``top_k`` candidates re-scored by the cross-encoder. Pending."""
        raise NotImplementedError("cross-encoder rerank pending")
