import torch

from experiments.single_jacobian_utils import matrix_statistics, position_policy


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
