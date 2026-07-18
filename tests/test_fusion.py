import pytest

from manifest_rag.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_math_on_synthetic_rankings() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    scores = dict(fused)

    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 63)
    # exact ties (a==b, c==d) break deterministically by id
    assert [item_id for item_id, _ in fused] == ["a", "b", "c", "d"]


def test_rrf_weights_scale_contributions() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=10, weights=[1.0, 0.0])
    scores = dict(fused)

    assert scores["a"] == pytest.approx(1 / 11)
    assert scores["b"] == pytest.approx(1 / 12)
    assert [item_id for item_id, _ in fused] == ["a", "b"]


def test_rrf_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
