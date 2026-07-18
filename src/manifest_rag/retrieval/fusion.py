"""Reciprocal Rank Fusion (RRF) of multiple retrievers' rankings."""

from collections.abc import Mapping, Sequence

from manifest_rag.models import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: ``score(d) = sum_i w_i / (k + rank_i(d))``, rank from 1.

    Ids absent from a ranking contribute nothing for that ranking. Returns
    ``(id, score)`` pairs sorted by score descending, then id ascending so
    ties break deterministically.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings length")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def fuse_retrieved(
    results: Mapping[str, Sequence[RetrievedChunk]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Convenience wrapper: fuse per-retriever ``RetrievedChunk`` lists by chunk_id."""
    rankings = [[item.chunk.chunk_id for item in ranked] for ranked in results.values()]
    return reciprocal_rank_fusion(rankings, k=k)
