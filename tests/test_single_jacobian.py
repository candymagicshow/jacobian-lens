import torch

from experiments.single_jacobian_utils import (
    compare_full_matrices,
    compare_selected_rows,
    direct_estimator_rows,
    matrix_statistics,
    position_policy,
    validate_matrix_assembly,
    validate_selected_rows,
)
from jlens.fitting import jacobian_for_prompt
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
