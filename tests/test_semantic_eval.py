import json
from types import SimpleNamespace

import pytest
import torch

from experiments.semantic_eval_utils import (
    CONTROL_SEEDS,
    NEXT_TOKEN_INTERPRETATION,
    activation_at_source_position,
    aggregate_records,
    alias_token_policy,
    apply_controls,
    column_permutation,
    frobenius_matched_random,
    paired_bootstrap_interval,
    row_permutation,
    score_logits,
    sha256_json,
    stable_topk,
    token_rank,
    validate_frozen_evaluations,
)


class _Tokenizer:
    def __call__(self, text, **_kwargs):
        ids = [ord(character) % 31 for character in text]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids, **_kwargs):
        return "".join(chr(65 + int(token_id)) for token_id in ids)


def test_known_target_rank_aliases_hits_and_distractor_margin():
    logits = torch.tensor([0.0, 4.0, 1.0, 3.0, 2.0])
    assert token_rank(logits, 1) == 1
    assert token_rank(logits, 3) == 2
    result = score_logits(logits, [4, 3], distractor_token_ids=[2], top_k=5)
    assert result["minimum_target_rank"] == 2
    assert result["best_target_token_id"] == 3
    assert result["reciprocal_rank"] == 0.5
    assert not result["hit_at_1"]
    assert result["hit_at_5"]
    assert result["target_vs_distractor_margin"] == 2.0


def test_source_position_t_selects_residual_for_next_token_readout():
    activations = torch.arange(24).reshape(1, 3, 8)
    assert torch.equal(activation_at_source_position(activations, 1), activations[0, 1])
    assert not torch.equal(
        activation_at_source_position(activations, 1), activations[0, 2]
    )
    with pytest.raises(ValueError, match="range"):
        activation_at_source_position(activations, 3)


def test_stable_topk_uses_token_id_for_ties():
    values, ids = stable_topk(torch.tensor([1.0, 3.0, 3.0, 2.0]), 4)
    assert ids.tolist() == [1, 2, 3, 0]
    assert values.tolist() == [3.0, 3.0, 2.0, 1.0]
    assert token_rank(torch.tensor([1.0, 3.0, 3.0, 2.0]), 2) == 2


def test_permutation_controls_and_random_norm_match():
    jacobian = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    residual = torch.tensor([1.0, 2.0, 3.0, 4.0])
    row_indices = row_permutation(4, 1)
    column_indices, inverse = column_permutation(4, 2)
    random = frobenius_matched_random(jacobian, 3)
    controls = apply_controls(
        residual,
        jacobian,
        random,
        row_indices=row_indices,
        column_inverse_indices=inverse,
    )
    assert torch.equal(controls["row_permuted"], (jacobian @ residual)[row_indices])
    assert torch.equal(
        controls["column_permuted"], jacobian[:, column_indices] @ residual
    )
    assert torch.allclose(random.norm(), jacobian.norm(), rtol=1e-6)
    assert torch.equal(
        jacobian[row_indices].norm(dim=1).sort().values,
        jacobian.norm(dim=1).sort().values,
    )


def test_alias_policy_and_empty_or_nonfinite_rejection():
    tokenizer = _Tokenizer()
    policy = alias_token_policy(tokenizer, ["A", "BC"])
    assert ord("A") % 31 in policy["accepted_token_ids"]
    assert any(not candidate["single_token"] for candidate in policy["candidates"])
    with pytest.raises(ValueError, match="empty"):
        score_logits(torch.zeros(4), [])
    with pytest.raises(ValueError, match="NaN/Inf"):
        score_logits(torch.tensor([0.0, float("nan")]), [0])


def test_aggregate_metrics_and_deterministic_bootstrap():
    records = []
    for rank, top in ((1, 4), (2, 4), (10, 3), (20, 2)):
        records.append(
            {
                "minimum_target_rank": rank,
                "reciprocal_rank": 1 / rank,
                "hit_at_1": rank <= 1,
                "hit_at_5": rank <= 5,
                "hit_at_10": rank <= 10,
                "hit_at_50": rank <= 50,
                "best_target_logit": 1.0,
                "target_vs_distractor_margin": None,
                "top_token_id": top,
                "top_k_token_ids": [top, 1, 2],
                "nan_count": 0,
                "inf_count": 0,
                "logits_variance": 2.0,
            }
        )
    summary = aggregate_records(records)
    assert summary["mean_reciprocal_rank"] == pytest.approx(
        (1 + 0.5 + 0.1 + 0.05) / 4
    )
    assert summary["hit_at_10"] == 0.75
    assert summary["most_common_top1_fraction"] == 0.5
    assert summary["possible_collapse"]
    first = paired_bootstrap_interval([1, 2, 3], [0, 1, 1], samples=1000, seed=7)
    second = paired_bootstrap_interval([1, 2, 3], [0, 1, 1], samples=1000, seed=7)
    assert first == second


def test_frozen_manifest_position_token_and_provenance_rejection(tmp_path):
    tokenizer = _Tokenizer()
    prompt = "ABC"
    token_ids = tokenizer(prompt).input_ids[0].tolist()
    item = {
        "evaluation_id": "synthetic/known-rank/target-00",
        "raw_prompt": prompt,
        "token_ids": token_ids,
        "source_position": 1,
        "source_token_id": token_ids[1],
        "accepted_token_ids": [1],
        "primary_eligible": True,
        "next_token_interpretation": NEXT_TOKEN_INTERPRETATION,
    }
    metric_definitions = {"rank": "one-based"}
    protocol = {
        "items": [item],
        "control_seeds": CONTROL_SEEDS,
        "metric_definitions": metric_definitions,
    }
    manifest = {
        "tokenizer_sha256": "a" * 64,
        **protocol,
        "protocol_sha256": sha256_json(protocol),
    }
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert validate_frozen_evaluations(
        path, tokenizer, tokenizer_sha256="a" * 64
    ) == manifest

    wrong = json.loads(path.read_text())
    wrong["items"][0]["source_position"] = 2
    path.write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ValueError, match="source token mismatch"):
        validate_frozen_evaluations(path, tokenizer, tokenizer_sha256="a" * 64)

    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer fingerprint"):
        validate_frozen_evaluations(path, tokenizer, tokenizer_sha256="b" * 64)

    wrong = json.loads(json.dumps(manifest))
    wrong["items"][0]["next_token_interpretation"] = "read activation at t+1"
    path.write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ValueError, match="next-token interpretation"):
        validate_frozen_evaluations(path, tokenizer, tokenizer_sha256="a" * 64)

    wrong = json.loads(json.dumps(manifest))
    wrong["items"][0]["token_ids"][0] = -1
    wrong["protocol_sha256"] = sha256_json(
        {
            "items": wrong["items"],
            "control_seeds": wrong["control_seeds"],
            "metric_definitions": wrong["metric_definitions"],
        }
    )
    path.write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ValueError, match="retokenization mismatch"):
        validate_frozen_evaluations(path, tokenizer, tokenizer_sha256="a" * 64)
