import json

import pytest
import torch

from experiments.single_jacobian_utils import (
    causal_position_spot_check,
    compare_full_matrices,
    compare_selected_rows,
    direct_estimator_rows,
    matrix_statistics,
    position_policy,
    validate_matrix_assembly,
    validate_selected_rows,
)
from experiments.validate_single_jacobian_load import (
    load_experiment_lens,
    validate_load,
)
from jlens.fitting import jacobian_for_prompt
from jlens.lens import JacobianLens
from tests.tiny import TinyDecoder


def test_position_policy_matches_estimator_mask():
    policy = position_policy(45, skip_first=16)
    assert policy["skipped_prefix_positions"] == list(range(16))
    assert policy["excluded_final_position"] == 44
    assert policy["source_positions"] == list(range(16, 44))
    assert policy["target_positions"] == list(range(16, 44))
    assert policy["source_position_count"] == 28
    assert policy["target_position_count"] == 28


def test_matrix_statistics_on_diagonal_matrix():
    matrix = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    stats = matrix_statistics(matrix)
    assert stats["shape"] == [3, 3]
    assert stats["finite_fraction"] == 1.0
    assert stats["nan_count"] == stats["inf_count"] == 0
    assert stats["frobenius_norm"] == torch.tensor(14.0).sqrt().item()
    assert stats["diagonal_frobenius_energy_ratio"] == 1.0
    assert stats["off_diagonal"]["mean"] == 0.0
    assert stats["off_diagonal"]["standard_deviation"] == 0.0


def test_full_matrix_rows_match_independent_direct_autograd():
    model = TinyDecoder(n_layers=4, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prompt = "the quick brown fox jumps over the lazy dog"
    matrix = jacobian_for_prompt(
        model,
        prompt,
        source_layers=[2],
        target_layer=3,
        dim_batch=1,
        max_seq_len=48,
        skip_first=4,
    )[0][2]
    input_ids = model.encode(prompt, max_length=48)
    policy = position_policy(input_ids.shape[1], skip_first=4)
    references = direct_estimator_rows(
        model,
        input_ids,
        source_layer=2,
        target_layer=3,
        source_positions=policy["source_positions"],
        target_positions=policy["target_positions"],
        output_dimensions=[0, 2, 5, 7],
    )
    comparisons = compare_selected_rows(matrix, references)
    validate_selected_rows(
        comparisons, relative_l2_limit=1e-6, cosine_minimum=0.999999
    )
    assert all(metrics["maximum_absolute_error"] == 0 for metrics in comparisons.values())


def test_non_adjacent_full_matrix_matches_direct_autograd_and_is_causal():
    model = TinyDecoder(n_layers=6, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prompt = "the quick brown fox jumps over the lazy dog"
    matrix = jacobian_for_prompt(
        model,
        prompt,
        source_layers=[1],
        target_layer=5,
        dim_batch=4,
        max_seq_len=48,
        skip_first=4,
    )[0][1]
    input_ids = model.encode(prompt, max_length=48)
    policy = position_policy(input_ids.shape[1], skip_first=4)
    references = direct_estimator_rows(
        model,
        input_ids,
        source_layer=1,
        target_layer=5,
        source_positions=policy["source_positions"],
        target_positions=policy["target_positions"],
        output_dimensions=[0, 2, 5, 7],
    )
    comparisons = compare_selected_rows(matrix, references)
    validate_selected_rows(
        comparisons, relative_l2_limit=1e-6, cosine_minimum=0.999999
    )
    causal = causal_position_spot_check(
        model,
        input_ids,
        source_layer=1,
        target_layer=5,
        target_positions=[3, 7, 11],
    )
    assert causal["passed"]
    assert all(
        check["forbidden_future_max_gradient_norm"] == 0
        for check in causal["checks"].values()
    )


def test_dim_batch_full_matrix_assembly_matches():
    model = TinyDecoder(n_layers=4, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prompt = "the quick brown fox jumps over the lazy dog"
    matrices = {}
    for dim_batch in (1, 4):
        matrices[dim_batch] = jacobian_for_prompt(
            model,
            prompt,
            source_layers=[2],
            target_layer=3,
            dim_batch=dim_batch,
            max_seq_len=48,
            skip_first=4,
        )[0][2]
    comparison = compare_full_matrices(
        matrices[1],
        matrices[4],
        sample_rows=8,
        seed=0,
        selected_dimensions=[0, 2, 5, 7],
    )
    validate_matrix_assembly(
        comparison, relative_frobenius_limit=1e-6, cosine_minimum=0.999999
    )
    assert comparison["maximum_absolute_error"] == 0.0
    assert comparison["relative_frobenius_error"] == 0.0
    assert -1.0 <= comparison["flattened_cosine_similarity"] <= 1.0


def test_independent_saved_lens_round_trip_and_provenance(tmp_path):
    matrix = torch.randn(8, 8)
    provenance = {
        "model_config_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "source_layer": 2,
        "target_layer": 5,
        "hidden_size": 8,
    }
    fp32_path = tmp_path / "full.pt"
    lens_path = tmp_path / "lens.pt"
    manifest_path = tmp_path / "manifest.json"
    torch.save({"jacobian": matrix, "provenance": provenance}, fp32_path)
    JacobianLens(
        {2: matrix}, n_prompts=1, d_model=8, provenance=provenance
    ).save(str(lens_path))
    manifest_path.write_text(json.dumps({"provenance": provenance}), encoding="utf-8")
    result = validate_load(lens_path, fp32_path, manifest_path)
    assert result["metadata_preserved"]
    assert result["wrong_model_provenance_rejected"]
    assert result["wrong_source_layer_rejected"]
    assert result["wrong_target_layer_rejected"]
    assert result["wrong_prompt_hash_rejected"]
    assert result["missing_expected_provenance_rejected"]
    assert result["matrix_round_trip"]["relative_frobenius_error"] < 0.001

    for field, wrong_value in (
        ("source_layer", 1),
        ("target_layer", 4),
        ("prompt_sha256", "0" * 64),
    ):
        wrong = {**provenance, field: wrong_value}
        with pytest.raises(ValueError, match="provenance mismatch"):
            load_experiment_lens(lens_path, expected_provenance=wrong)

    with pytest.raises(ValueError, match="requires expected_provenance"):
        load_experiment_lens(lens_path, expected_provenance=None)
