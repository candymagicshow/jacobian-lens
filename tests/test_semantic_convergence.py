import pytest

from experiments.analyze_semantic_convergence import (
    aligned_topk_jaccard,
    metric_dispersion,
)
from experiments.semantic_eval_utils import spearman_correlation


def test_aligned_topk_jaccard_preserves_item_pairing():
    assert aligned_topk_jaccard([[1, 2], [3, 4]], [[1, 2], [3, 5]]) == pytest.approx(
        (1.0 + 1 / 3) / 2
    )
    with pytest.raises(ValueError, match="non-empty"):
        aligned_topk_jaccard([], [])
    with pytest.raises(ValueError, match="equal length"):
        aligned_topk_jaccard([[1]], [[1], [2]])


def test_metric_dispersion_and_spearman_direction():
    result = metric_dispersion([1.0, 2.0, 3.0, 4.0])
    assert result["mean"] == 2.5
    assert result["population_variance"] == 1.25
    assert result["range"] == 3.0
    assert spearman_correlation([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
