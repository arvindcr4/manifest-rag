"""Cross-encoder reranking of fused retrieval candidates."""

from collections.abc import Callable, Sequence

from manifest_rag.models import RetrievedChunk

PairScorer = Callable[[Sequence[tuple[str, str]]], Sequence[float]]
"""Scores (query, passage) pairs; injectable so tests avoid a model download."""


class CrossEncoderReranker:
    """Score (query, chunk.content) pairs with a cross-encoder; keep the top few.

    The sentence-transformers ``CrossEncoder`` is loaded lazily inside the
    first ``rerank`` call so torch stays optional at package-import time.
    """

    name = "rerank"

    def __init__(self, model_name: str, scorer: PairScorer | None = None) -> None:
        self._model_name = model_name
        self._scorer = scorer

    def _score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        if self._scorer is None:
            from sentence_transformers import CrossEncoder  # lazy: torch is heavy

            model = CrossEncoder(self._model_name)
            self._scorer = lambda batch: model.predict(
                list(batch), show_progress_bar=False
            ).tolist()
        return self._scorer(pairs)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return ``top_k`` candidates re-scored by the cross-encoder."""
        if not candidates:
            return []
        scores = self._score([(query, candidate.chunk.content) for candidate in candidates])
        rescored = [
            RetrievedChunk(chunk=candidate.chunk, score=float(score), retriever=self.name)
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return rescored[:top_k]
