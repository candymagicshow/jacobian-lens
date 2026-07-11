import torch

from experiments.smoke_qwen4b import compare_logits


def test_compare_logits_identical():
    logits = torch.randn(1, 3, 11)
    metrics = compare_logits(logits, logits.clone())
    assert metrics["shape_match"]
    assert metrics["top1_match_fraction"] == 1.0
    assert metrics["top5_overlap_min"] == 5
    assert metrics["maximum_absolute_error"] == 0.0
    assert metrics["relative_l2_error"] == 0.0
    assert metrics["cosine_similarity"] == 1.0


def test_compare_logits_shape_mismatch_stops_before_metrics():
    metrics = compare_logits(torch.randn(1, 3, 11), torch.randn(1, 2, 11))
    assert metrics == {
        "shape_match": False,
        "reference_shape": [1, 3, 11],
        "candidate_shape": [1, 2, 11],
    }
