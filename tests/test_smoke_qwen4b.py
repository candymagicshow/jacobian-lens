import torch

from experiments.smoke_qwen4b import (
    _fingerprint_files,
    _selected_activation_gradients,
    _write_manifest,
    compare_gradients,
    compare_logits,
    gradient_statistics,
    run_causality_check,
    summarize_bos_control,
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
    assert abs(metrics["cosine_similarity"] - 1.0) < 1e-6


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


def test_fingerprint_and_manifest_round_trip(tmp_path):
    first = tmp_path / "config.json"
    second = tmp_path / "model.safetensors"
    first.write_bytes(b"config")
    second.write_bytes(b"weights")
    fingerprint = _fingerprint_files(tmp_path, [second, first])
    assert len(fingerprint["sha256"]) == 64
    assert [entry["path"] for entry in fingerprint["files"]] == [
        "config.json",
        "model.safetensors",
    ]

    manifest_path = tmp_path / "artifacts" / "manifest.json"
    _write_manifest(manifest_path, {"fingerprint": fingerprint})
    assert manifest_path.is_file()
    assert not list(manifest_path.parent.glob("*.tmp.*"))


def test_bos_control_reports_missing_tokenizer_bos():
    comparisons = [
        {"case": "plain", "force_bos": False, "token_ids": [1, 2]},
        {"case": "plain", "force_bos": True, "token_ids": [1, 2]},
    ]
    result = summarize_bos_control(
        comparisons, tokenizer_bos_token_id=None, config_bos_token_id=1
    )
    assert result["status"] == "unsupported_tokenizer_has_no_bos_token_id"
    assert not result["any_tokenization_effect"]
