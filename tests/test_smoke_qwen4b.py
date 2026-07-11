import torch

from experiments.smoke_qwen4b import (
    _selected_activation_gradients,
    compare_gradients,
    compare_logits,
    gradient_statistics,
    run_causality_check,
)
from tests.tiny import TinyDecoder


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


def test_selected_activation_gradients_are_finite_and_repeatable():
    model = TinyDecoder(n_layers=4, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    input_ids = model.encode("a sufficiently long tiny decoder prompt", max_length=48)
    kwargs = {
        "source_layer": 2,
        "target_layer": 3,
        "target_position": input_ids.shape[1] // 2,
        "output_dimensions": [0, 2, 5, 7],
        "batch_replication": 1,
    }
    first, graph_state = _selected_activation_gradients(model, input_ids, **kwargs)
    second, _ = _selected_activation_gradients(model, input_ids, **kwargs)
    assert graph_state["source_requires_grad"]
    assert graph_state["target_has_grad_fn"]
    for dimension in kwargs["output_dimensions"]:
        stats = gradient_statistics(first[dimension])
        assert stats["l2_norm"] > 0
        assert stats["nan_count"] == stats["inf_count"] == 0
        assert compare_gradients(first[dimension], second[dimension])["exactly_equal"]


def test_causality_check_rejects_no_valid_direction_on_tiny_model():
    model = TinyDecoder(n_layers=4, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    input_ids = model.encode("causal position check on a long prompt", max_length=48)
    result = run_causality_check(
        model,
        input_ids,
        source_layer=2,
        target_layer=3,
        output_dimension=0,
    )
    assert all(row["forbidden_future_max_norm"] == 0 for row in result["checks"])
