"""Frozen semantic-evaluation metrics, controls, and diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

CONTROL_SEEDS = {
    "row_permutation": {"12": 1012, "24": 1024, "34": 1034},
    "column_permutation": {"12": 2012, "24": 2024, "34": 2034},
    "matched_random": {"12": 3012, "24": 3024, "34": 3034},
    "paired_bootstrap": 4040,
}
TOP_K_VALUES = [1, 5, 10, 50]
VARIANTS = [
    "jacobian",
    "vanilla_logit_lens",
    "row_permuted",
    "column_permuted",
    "matched_random",
    "final_model",
]
NEXT_TOKEN_INTERPRETATION = (
    "read residual after source token; logits predict the token immediately following "
    "that position"
)


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def activation_at_source_position(
    activations: torch.Tensor, source_position: int
) -> torch.Tensor:
    """Select residual at token t; unembedding it is interpreted as predicting t+1."""
    if activations.ndim != 3 or activations.shape[0] != 1:
        raise ValueError("expected activation shape [1, sequence, hidden]")
    if source_position < 0 or source_position >= activations.shape[1]:
        raise ValueError("source position out of activation range")
    return activations[0, source_position]


def alias_token_policy(tokenizer: Any, aliases: Sequence[str]) -> dict[str, Any]:
    """Freeze raw/leading-space single-token aliases without model feedback."""
    candidates: list[dict[str, Any]] = []
    accepted_ids: set[int] = set()
    multi_token_forms: list[dict[str, Any]] = []
    for alias in aliases:
        for form, text in (("raw", alias), ("leading_space", f" {alias}")):
            token_ids = tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            ).input_ids[0].tolist()
            candidate = {
                "alias": alias,
                "form": form,
                "text": text,
                "token_ids": token_ids,
                "decoded_fragments": [
                    tokenizer.decode(
                        [token_id],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    for token_id in token_ids
                ],
                "single_token": len(token_ids) == 1,
            }
            candidates.append(candidate)
            if len(token_ids) == 1:
                accepted_ids.add(token_ids[0])
            else:
                multi_token_forms.append(candidate)
    return {
        "aliases": list(aliases),
        "candidates": candidates,
        "accepted_token_ids": sorted(accepted_ids),
        "multi_token_forms": multi_token_forms,
    }


def stable_topk(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k sorted by descending logit and then ascending token ID."""
    if logits.ndim != 1:
        raise ValueError("stable_topk expects one-dimensional logits")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN/Inf")
    k = min(k, logits.numel())
    values, token_ids = torch.topk(logits, k, sorted=False)
    id_order = torch.argsort(token_ids, stable=True)
    values = values[id_order]
    token_ids = token_ids[id_order]
    value_order = torch.argsort(values, descending=True, stable=True)
    return values[value_order], token_ids[value_order]


def token_rank(logits: torch.Tensor, token_id: int) -> int:
    """One-based full-vocabulary rank with token-ID tie breaking."""
    if logits.ndim != 1:
        raise ValueError("token_rank expects one-dimensional logits")
    if token_id < 0 or token_id >= logits.numel():
        raise ValueError(f"token ID {token_id} outside vocabulary")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN/Inf")
    target = logits[token_id]
    token_ids = torch.arange(logits.numel(), device=logits.device)
    preceding = (logits > target) | ((logits == target) & (token_ids < token_id))
    return int(preceding.sum().item()) + 1


def score_logits(
    logits: torch.Tensor,
    accepted_token_ids: Sequence[int],
    *,
    distractor_token_ids: Sequence[int] = (),
    top_k: int = 50,
) -> dict[str, Any]:
    """Score a frozen accepted-token set against one logits vector."""
    accepted = sorted(set(accepted_token_ids))
    if not accepted:
        raise ValueError("accepted token set is empty")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN/Inf")
    ranks = {str(token_id): token_rank(logits, token_id) for token_id in accepted}
    best_token = min(accepted, key=lambda token_id: (ranks[str(token_id)], token_id))
    minimum_rank = ranks[str(best_token)]
    target_logits = {str(token_id): logits[token_id].item() for token_id in accepted}
    best_target_logit = max(target_logits.values())
    distractors = sorted(set(distractor_token_ids))
    margin = None
    if distractors:
        margin = best_target_logit - max(logits[token_id].item() for token_id in distractors)
    top_values, top_ids = stable_topk(logits, top_k)
    return {
        "accepted_token_ranks": ranks,
        "target_token_logits": target_logits,
        "best_target_token_id": best_token,
        "minimum_target_rank": minimum_rank,
        "reciprocal_rank": 1.0 / minimum_rank,
        **{f"hit_at_{k}": minimum_rank <= k for k in TOP_K_VALUES},
        "best_target_logit": best_target_logit,
        "target_vs_distractor_margin": margin,
        "top_token_id": int(top_ids[0]),
        "top_k_token_ids": top_ids.cpu().tolist(),
        "top_k_logits": top_values.float().cpu().tolist(),
        "logits_variance": logits.float().var(unbiased=False).item(),
        "nan_count": int(torch.isnan(logits).sum()),
        "inf_count": int(torch.isinf(logits).sum()),
    }


def row_permutation(d_model: int, seed: int) -> torch.Tensor:
    return torch.randperm(d_model, generator=torch.Generator().manual_seed(seed))


def column_permutation(d_model: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    permutation = torch.randperm(
        d_model, generator=torch.Generator().manual_seed(seed)
    )
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(d_model)
    return permutation, inverse


def frobenius_matched_random(reference: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random = torch.randn(reference.shape, generator=generator, dtype=torch.float32)
    reference_norm = reference.float().norm()
    random_norm = random.norm()
    if reference_norm == 0 or random_norm == 0:
        raise ValueError("cannot norm-match an all-zero matrix")
    random *= reference_norm / random_norm
    return random


def apply_controls(
    residual: torch.Tensor,
    jacobian: torch.Tensor,
    random_matrix: torch.Tensor,
    *,
    row_indices: torch.Tensor,
    column_inverse_indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Apply J and three frozen controls to a single residual vector."""
    if residual.ndim != 1:
        raise ValueError("control residual must be one-dimensional")
    transported = residual @ jacobian.T
    return {
        "jacobian": transported,
        "row_permuted": transported[row_indices],
        "column_permuted": residual[column_inverse_indices] @ jacobian.T,
        "matched_random": residual @ random_matrix.T,
        "vanilla_logit_lens": residual,
    }


def mean_pairwise_jaccard(token_sets: Sequence[set[int]]) -> float:
    if len(token_sets) < 2:
        return 1.0
    total = 0.0
    count = 0
    for left_index in range(len(token_sets)):
        for right_index in range(left_index + 1, len(token_sets)):
            left, right = token_sets[left_index], token_sets[right_index]
            total += len(left & right) / max(1, len(left | right))
            count += 1
    return total / count


def aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot aggregate an empty record set")
    ranks = np.asarray([record["minimum_target_rank"] for record in records])
    top_ids = [int(record["top_token_id"]) for record in records]
    frequencies = Counter(top_ids)
    probabilities = np.asarray(list(frequencies.values()), dtype=np.float64) / len(top_ids)
    top10_sets = [set(record["top_k_token_ids"][:10]) for record in records]
    most_common_id, most_common_count = frequencies.most_common(1)[0]
    return {
        "n_items": len(records),
        "mean_reciprocal_rank": float(
            np.mean([record["reciprocal_rank"] for record in records])
        ),
        "median_target_rank": float(np.median(ranks)),
        "mean_log_rank": float(np.mean(np.log(ranks))),
        **{
            f"hit_at_{k}": float(
                np.mean([record[f"hit_at_{k}"] for record in records])
            )
            for k in TOP_K_VALUES
        },
        "mean_target_logit": float(
            np.mean([record["best_target_logit"] for record in records])
        ),
        "mean_target_vs_distractor_margin": (
            float(
                np.mean(
                    [
                        record["target_vs_distractor_margin"]
                        for record in records
                        if record["target_vs_distractor_margin"] is not None
                    ]
                )
            )
            if any(
                record["target_vs_distractor_margin"] is not None
                for record in records
            )
            else None
        ),
        "top1_unique_token_ratio": len(frequencies) / len(top_ids),
        "most_common_top1_token_id": most_common_id,
        "most_common_top1_fraction": most_common_count / len(top_ids),
        "possible_collapse": most_common_count / len(top_ids) > 0.25,
        "top1_token_entropy_nats": float(
            -(probabilities * np.log(probabilities)).sum()
        ),
        "mean_pairwise_top10_jaccard": mean_pairwise_jaccard(top10_sets),
        "nan_count": sum(record["nan_count"] for record in records),
        "inf_count": sum(record["inf_count"] for record in records),
        "mean_logits_variance": float(
            np.mean([record["logits_variance"] for record in records])
        ),
    }


def summarize_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (
            record["lens_id"],
            record["source_layer"],
            record["variant"],
            record["task_group"],
        )
        groups[key].append(record)
        overall_key = (
            record["lens_id"],
            record["source_layer"],
            record["variant"],
            "overall",
        )
        groups[overall_key].append(record)
    output: list[dict[str, Any]] = []
    for (lens_id, layer, variant, group), values in sorted(groups.items()):
        output.append(
            {
                "lens_id": lens_id,
                "source_layer": layer,
                "variant": variant,
                "task_group": group,
                **aggregate_records(values),
            }
        )
    return output


def paired_bootstrap_interval(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    samples: int = 10_000,
    seed: int,
) -> dict[str, float]:
    candidate_values = np.asarray(candidate, dtype=np.float64)
    baseline_values = np.asarray(baseline, dtype=np.float64)
    if candidate_values.shape != baseline_values.shape or not candidate_values.size:
        raise ValueError("paired bootstrap inputs must be non-empty and aligned")
    differences = candidate_values - baseline_values
    rng = np.random.default_rng(seed)
    bootstrapped = np.empty(samples, dtype=np.float64)
    batch_size = 1000
    for start in range(0, samples, batch_size):
        count = min(batch_size, samples - start)
        indices = rng.integers(0, differences.size, size=(count, differences.size))
        bootstrapped[start : start + count] = differences[indices].mean(axis=1)
    return {
        "paired_mean_difference": float(differences.mean()),
        "ci95_low": float(np.quantile(bootstrapped, 0.025)),
        "ci95_high": float(np.quantile(bootstrapped, 0.975)),
        "bootstrap_samples": samples,
        "seed": seed,
    }


def paired_bootstrap_report(
    records: Sequence[dict[str, Any]],
    *,
    samples: int = 10_000,
    seed: int = CONTROL_SEEDS["paired_bootstrap"],
) -> list[dict[str, Any]]:
    comparisons = [
        "row_permuted",
        "column_permuted",
        "matched_random",
        "vanilla_logit_lens",
    ]
    indexed = {
        (
            record["lens_id"],
            record["source_layer"],
            record["task_group"],
            record["evaluation_id"],
            record["variant"],
        ): record
        for record in records
    }
    lens_layers = sorted(
        {(record["lens_id"], record["source_layer"]) for record in records}
    )
    output: list[dict[str, Any]] = []
    for lens_id, layer in lens_layers:
        groups = sorted(
            {
                record["task_group"]
                for record in records
                if record["lens_id"] == lens_id and record["source_layer"] == layer
            }
        )
        groups.append("overall")
        for group in groups:
            item_keys = sorted(
                {
                    record["evaluation_id"]
                    for record in records
                    if record["lens_id"] == lens_id
                    and record["source_layer"] == layer
                    and (group == "overall" or record["task_group"] == group)
                }
            )
            for baseline_variant in comparisons:
                jacobian_rows = [
                    indexed[
                        (
                            lens_id,
                            layer,
                            next(
                                record["task_group"]
                                for record in records
                                if record["lens_id"] == lens_id
                                and record["source_layer"] == layer
                                and record["evaluation_id"] == item_id
                            ),
                            item_id,
                            "jacobian",
                        )
                    ]
                    for item_id in item_keys
                ]
                baseline_rows = [
                    indexed[
                        (
                            lens_id,
                            layer,
                            row["task_group"],
                            row["evaluation_id"],
                            baseline_variant,
                        )
                    ]
                    for row in jacobian_rows
                ]
                for metric in ("reciprocal_rank", "hit_at_10"):
                    metric_seed = seed + int(
                        hashlib.sha256(
                            f"{lens_id}|{layer}|{group}|{baseline_variant}|{metric}".encode()
                        ).hexdigest()[:8],
                        16,
                    )
                    output.append(
                        {
                            "lens_id": lens_id,
                            "source_layer": layer,
                            "task_group": group,
                            "candidate": "jacobian",
                            "baseline": baseline_variant,
                            "metric": metric,
                            "n_items": len(item_keys),
                            **paired_bootstrap_interval(
                                [float(row[metric]) for row in jacobian_rows],
                                [float(row[metric]) for row in baseline_rows],
                                samples=samples,
                                seed=metric_seed,
                            ),
                        }
                    )
    return output


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman inputs must have equal length >= 2")

    def rankdata(values: Sequence[float]) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        order = np.argsort(array, kind="mergesort")
        ranks = np.empty(len(array), dtype=np.float64)
        index = 0
        while index < len(array):
            end = index + 1
            while end < len(array) and array[order[end]] == array[order[index]]:
                end += 1
            ranks[order[index:end]] = (index + end - 1) / 2.0
            index = end
        return ranks

    left_ranks, right_ranks = rankdata(left), rankdata(right)
    if left_ranks.std() == 0 or right_ranks.std() == 0:
        return 0.0
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def validate_frozen_evaluations(
    path: Path, tokenizer: Any, *, tokenizer_sha256: str
) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("evaluation tokenizer fingerprint mismatch")
    if manifest["control_seeds"] != CONTROL_SEEDS:
        raise ValueError("evaluation control seeds changed")
    for item in manifest["items"]:
        token_ids = tokenizer(
            item["raw_prompt"], return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()
        if token_ids != item["token_ids"]:
            raise ValueError(f"retokenization mismatch for {item['evaluation_id']}")
        if item["source_position"] < 0 or item["source_position"] >= len(token_ids):
            raise ValueError(f"source position out of range for {item['evaluation_id']}")
        if token_ids[item["source_position"]] != item["source_token_id"]:
            raise ValueError(f"source token mismatch for {item['evaluation_id']}")
        if item.get("next_token_interpretation") != NEXT_TOKEN_INTERPRETATION:
            raise ValueError(
                f"next-token interpretation mismatch for {item['evaluation_id']}"
            )
        if item["primary_eligible"] and not item["accepted_token_ids"]:
            raise ValueError(f"eligible item has no target IDs: {item['evaluation_id']}")
        if not item["primary_eligible"] and item["accepted_token_ids"]:
            raise ValueError(f"excluded item unexpectedly has target IDs: {item['evaluation_id']}")
    calculated = sha256_json(
        {
            "items": manifest["items"],
            "control_seeds": manifest["control_seeds"],
            "metric_definitions": manifest["metric_definitions"],
        }
    )
    if calculated != manifest["protocol_sha256"]:
        raise ValueError("evaluation protocol hash mismatch")
    return manifest


def exact_fixed_token_sets(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Flag layers whose top-10 sets are identical for every evaluation item."""
    groups: dict[tuple[str, str], list[tuple[int, ...]]] = defaultdict(list)
    for record in records:
        if record["variant"] == "jacobian":
            groups[(record["lens_id"], str(record["source_layer"]))].append(
                tuple(record["top_k_token_ids"][:10])
            )
    return {
        f"{lens_id}:L{layer}": len(set(values)) == 1
        for (lens_id, layer), values in sorted(groups.items())
    }
