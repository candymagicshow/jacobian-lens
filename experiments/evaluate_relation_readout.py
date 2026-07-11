"""Run the frozen Qwen3-4B controlled relation-readout pilot."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from experiments.compute_single_jacobian import RunLog, _load_model
from experiments.multiprompt_utils import file_sha256
from experiments.relation_readout_utils import (
    ASYMMETRIC_RELATIONS,
    BOOTSTRAP_SAMPLES,
    PRIMARY_LAYER,
    RELATION_IDS,
    ROLE_NAMES,
    SOURCE_LAYERS,
    SYMMETRIC_RELATIONS,
    TEMPLATE_IDS,
    macro_f1,
    pearson_correlation,
    rank_correlation,
    relation_bootstrap,
    render_control_prompt,
    score_relation_logits,
    statistics_mean,
    suffix_independence_errors,
    validate_frozen_relation_data,
)
from experiments.semantic_eval_utils import (
    CONTROL_SEEDS,
    apply_controls,
    column_permutation,
    frobenius_matched_random,
    row_permutation,
    stable_topk,
    token_rank,
)
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    SmokeFailure,
    _git_state,
    _model_fingerprints,
    _resolve_model_path,
    _write_manifest,
)
from experiments.validate_single_jacobian_load import load_experiment_lens
from jlens.hooks import ActivationRecorder

MATRIX_VARIANTS = (
    "jacobian",
    "vanilla_logit_lens",
    "row_permuted",
    "column_permuted",
    "matched_random",
)
DESTRUCTIVE_CONTROLS = (
    "row_permuted",
    "column_permuted",
    "matched_random",
)
INPUT_CONTROLS = (
    "a_only",
    "b_only",
    "source_pair",
    "mismatched_pair",
    "reversed_pair",
)
RESIDUAL_ATOL = 1e-5
LOGIT_ATOL = 1e-4
SCORE_ATOL = 1e-5


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/analogy/relation_readout_pilot.json"),
    )
    parser.add_argument(
        "--aliases",
        type=Path,
        default=Path("data/analogy/relation_aliases_qwen3.json"),
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path("data/analogy/relation_readout_prompts_qwen3.json"),
    )
    parser.add_argument("--pre-run-commit", required=True)
    parser.add_argument(
        "--lens-path",
        type=Path,
        default=Path("artifacts/lenses/qwen3_4b_semantic_100_fp16.pt"),
    )
    parser.add_argument(
        "--lens-manifest",
        type=Path,
        default=Path("artifacts/manifests/qwen3_4b_semantic_fit.json"),
    )
    parser.add_argument(
        "--shard-lens-path",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--shard-manifest",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("artifacts/evaluations/qwen3_4b_relation_readout_results.jsonl"),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("artifacts/evaluations/qwen3_4b_relation_readout_summary.csv"),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("artifacts/manifests/qwen3_4b_relation_readout.json"),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("artifacts/logs/qwen3_4b_relation_readout.txt"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_pre_run_commit(commit: str, paths: list[Path]) -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=repo, check=True)
    relative = [str(path.resolve().relative_to(repo)) for path in paths]
    subprocess.run(["git", "diff", "--exit-code", commit, "--", *relative], cwd=repo, check=True)
    resolved = subprocess.run(
        ["git", "rev-parse", commit],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "commit": resolved,
        "paths": [
            {"path": str(path.resolve()), "sha256": file_sha256(path.resolve())}
            for path in paths
        ],
        "unchanged_from_pre_run_commit": True,
    }


def _load_lens(path: Path, manifest_path: Path, lens_id: str) -> Any:
    manifest = _load_json(manifest_path)
    if "provenance" in manifest:
        expected = manifest["provenance"]
    else:
        expected = manifest["lenses"][lens_id]["provenance"]
    return load_experiment_lens(path, expected_provenance=expected)


def _prepare_matrix_controls(lens: Any, device: torch.device) -> dict[int, dict[str, torch.Tensor]]:
    controls = {}
    for layer in SOURCE_LAYERS:
        jacobian = lens.jacobians[layer].to(device)
        row_indices = row_permutation(
            lens.d_model, CONTROL_SEEDS["row_permutation"][str(layer)]
        ).to(device)
        _, column_inverse = column_permutation(
            lens.d_model, CONTROL_SEEDS["column_permutation"][str(layer)]
        )
        random = frobenius_matched_random(
            lens.jacobians[layer], CONTROL_SEEDS["matched_random"][str(layer)]
        ).to(device)
        controls[layer] = {
            "jacobian": jacobian,
            "row_indices": row_indices,
            "column_inverse": column_inverse.to(device),
            "random": random,
        }
    return controls


def _alias_ids(aliases: dict[str, Any]) -> dict[str, list[int]]:
    return {
        relation_id: aliases["relations"][relation_id]["primary_token_ids"]
        for relation_id in RELATION_IDS
    }


def _decode_top(tokenizer: Any, logits: torch.Tensor, k: int = 10) -> dict[str, Any]:
    values, ids = stable_topk(logits, k)
    token_ids = ids.tolist()
    return {
        "token_ids": token_ids,
        "fragments": [
            tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ],
        "logits": values.float().tolist(),
    }


def _score(
    logits: torch.Tensor,
    relation_id: str,
    answer_token_id: int,
    alias_ids: dict[str, list[int]],
    tokenizer: Any,
) -> dict[str, Any]:
    logits = logits.float()
    result = score_relation_logits(logits, relation_id, alias_ids, top_k=50)
    result["top_k_decoded_fragments"] = [
        tokenizer.decode(
            [token_id],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for token_id in result["top_k_token_ids"]
    ]
    answer_rank = token_rank(logits, answer_token_id)
    result.update(
        {
            "answer_token_id": answer_token_id,
            "answer_token_logit": float(logits[answer_token_id]),
            "answer_token_rank": answer_rank,
            "answer_reciprocal_rank": 1.0 / answer_rank,
            "answer_hit_at_1": answer_rank == 1,
            "answer_hit_at_10": answer_rank <= 10,
            "nan_count": int(torch.isnan(logits).sum()),
            "inf_count": int(torch.isinf(logits).sum()),
        }
    )
    return result


def _capture_roles(
    model: Any,
    token_ids: list[int],
    positions: dict[str, int],
    *,
    layers: tuple[int, ...] = (*SOURCE_LAYERS, 35),
) -> dict[int, dict[str, torch.Tensor]]:
    input_ids = torch.tensor([token_ids], device=model.input_device)
    with ActivationRecorder(model.layers, at=layers) as recorder, torch.no_grad():
        model.forward(input_ids)
    return {
        layer: {
            role: recorder.activations[layer].detach()[0, position].cpu()
            for role, position in positions.items()
        }
        for layer in layers
    }


def _capture_two_suffixes(
    model: Any,
    first_ids: list[int],
    second_ids: list[int],
    positions: dict[str, int],
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, dict[str, torch.Tensor]]]:
    if len(first_ids) != len(second_ids):
        raise SmokeFailure("suffix-independence sequences must have equal token length")
    input_ids = torch.tensor([first_ids, second_ids], device=model.input_device)
    with ActivationRecorder(model.layers, at=SOURCE_LAYERS) as recorder, torch.no_grad():
        model.forward(input_ids)
    output = []
    for batch_index in (0, 1):
        output.append(
            {
                layer: {
                    role: recorder.activations[layer].detach()[batch_index, position].cpu()
                    for role, position in positions.items()
                }
                for layer in SOURCE_LAYERS
            }
        )
    return output[0], output[1]


def _main_forward_pass(
    *,
    model: Any,
    lens: Any,
    shard_lenses: dict[str, Any],
    controls: dict[int, dict[str, torch.Tensor]],
    prompts: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    alias_ids: dict[str, list[int]],
    log: RunLog,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    behavior_records: list[dict[str, Any]] = []
    activation_cache: dict[str, Any] = {}
    behavior_by_prompt: dict[str, bool] = {}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for index, prompt in enumerate(prompts):
        item = items[prompt["item_id"]]
        captured = _capture_roles(model, prompt["token_ids"], prompt["role_positions"])
        activation_cache[prompt["prompt_id"]] = captured
        answer_id = int(prompt["answer_token_id"])
        final_apply_logits = model.unembed(
            captured[35]["P_apply"].to(model.input_device)
        ).float()
        final_answer_rank = token_rank(final_apply_logits, answer_id)
        final_top = _decode_top(model.tokenizer, final_apply_logits, 10)
        behavior_correct = final_answer_rank == 1
        behavior_by_prompt[prompt["prompt_id"]] = behavior_correct
        behavior_records.append(
            {
                "record_type": "behavior",
                "prompt_id": prompt["prompt_id"],
                "item_id": prompt["item_id"],
                "relation_id": prompt["relation_id"],
                "template_id": prompt["template_id"],
                "position": "P_apply",
                "answer_token_id": answer_id,
                "answer_token_logit": float(final_apply_logits[answer_id]),
                "answer_token_rank": final_answer_rank,
                "answer_reciprocal_rank": 1.0 / final_answer_rank,
                "exact_next_token_correct": behavior_correct,
                "top_tokens": final_top,
            }
        )
        for layer in SOURCE_LAYERS:
            layer_control = controls[layer]
            for role in ROLE_NAMES:
                residual = captured[layer][role].float().to(model.input_device)
                variants = apply_controls(
                    residual,
                    layer_control["jacobian"],
                    layer_control["random"],
                    row_indices=layer_control["row_indices"],
                    column_inverse_indices=layer_control["column_inverse"],
                )
                stacked = torch.stack([variants[variant] for variant in MATRIX_VARIANTS])
                logits_batch = model.unembed(stacked).float()
                final_logits = model.unembed(
                    captured[35][role].to(model.input_device)
                ).float()
                final_reference = _decode_top(model.tokenizer, final_logits, 10)
                vanilla_reference = _decode_top(
                    model.tokenizer,
                    logits_batch[MATRIX_VARIANTS.index("vanilla_logit_lens")],
                    10,
                )
                for variant_index, variant in enumerate(MATRIX_VARIANTS):
                    records.append(
                        {
                            "record_type": "main_readout",
                            "lens_id": "semantic-100",
                            "lens_n_prompts": lens.n_prompts,
                            "prompt_id": prompt["prompt_id"],
                            "item_id": prompt["item_id"],
                            "relation_id": prompt["relation_id"],
                            "directionality": item["directionality"],
                            "template_id": prompt["template_id"],
                            "position": role,
                            "source_layer": layer,
                            "variant": variant,
                            "behavior_correct": behavior_correct,
                            **_score(
                                logits_batch[variant_index],
                                prompt["relation_id"],
                                answer_id,
                                alias_ids,
                                model.tokenizer,
                            ),
                            "final_model_top_tokens": final_reference,
                            "vanilla_logit_lens_top_tokens": vanilla_reference,
                        }
                    )
        shard_logits = []
        shard_ids = []
        residual = captured[PRIMARY_LAYER]["P_bridge"].float().to(model.input_device)
        for shard_id, shard_lens in shard_lenses.items():
            shard_ids.append(shard_id)
            shard_logits.append(
                model.unembed(
                    residual @ shard_lens.jacobians[PRIMARY_LAYER].to(model.input_device).T
                ).float()
            )
        for shard_id, shard_lens, logits in zip(
            shard_ids, shard_lenses.values(), shard_logits, strict=True
        ):
            records.append(
                {
                    "record_type": "main_readout",
                    "lens_id": shard_id,
                    "lens_n_prompts": shard_lens.n_prompts,
                    "prompt_id": prompt["prompt_id"],
                    "item_id": prompt["item_id"],
                    "relation_id": prompt["relation_id"],
                    "directionality": item["directionality"],
                    "template_id": prompt["template_id"],
                    "position": "P_bridge",
                    "source_layer": PRIMARY_LAYER,
                    "variant": "jacobian",
                    "behavior_correct": behavior_correct,
                    **_score(
                        logits,
                        prompt["relation_id"],
                        answer_id,
                        alias_ids,
                        model.tokenizer,
                    ),
                    "final_model_top_tokens": _decode_top(
                        model.tokenizer,
                        model.unembed(captured[35]["P_bridge"].to(model.input_device)).float(),
                        10,
                    ),
                    "vanilla_logit_lens_top_tokens": None,
                }
            )
        if (index + 1) % 24 == 0:
            log.emit(
                "main_readout_progress",
                completed=index + 1,
                total=len(prompts),
                wall_clock_seconds=time.perf_counter() - started,
                cuda_allocated_bytes=torch.cuda.memory_allocated(),
                cuda_reserved_bytes=torch.cuda.memory_reserved(),
                process_rss_bytes=psutil.Process().memory_info().rss,
            )
    resources = {
        "stage": "main_readout",
        "wall_clock_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "prompt_count": len(prompts),
        "record_count": len(records),
    }
    return records, behavior_records, activation_cache, {
        "behavior_by_prompt": behavior_by_prompt,
        "resources": resources,
    }


def _transport_logits(model: Any, jacobian: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    value = residual.float().to(model.input_device) @ jacobian.to(model.input_device).T
    return model.unembed(value).float()


def _suffix_independence(
    *,
    model: Any,
    lens: Any,
    prompts: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    activation_cache: dict[str, Any],
    alias_ids: dict[str, list[int]],
    log: RunLog,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    prompt_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for prompt in prompts:
        item = items[prompt["item_id"]]
        prompt_groups[(prompt["relation_id"], prompt["template_id"], item["A"], item["B"])].append(prompt)
    checks = []

    def compare(
        prompt_id: str,
        comparison: str,
        role: str,
        layer: int,
        left: torch.Tensor,
        right: torch.Tensor,
        relation_id: str,
    ) -> None:
        left_logits = _transport_logits(model, lens.jacobians[layer], left)
        right_logits = _transport_logits(model, lens.jacobians[layer], right)
        left_score = score_relation_logits(left_logits, relation_id, alias_ids)[
            "correct_relation_score"
        ]
        right_score = score_relation_logits(right_logits, relation_id, alias_ids)[
            "correct_relation_score"
        ]
        errors = suffix_independence_errors(
            left,
            right,
            left_logits,
            right_logits,
            left_score,
            right_score,
        )
        residual_max = errors["residual_max_absolute_error"]
        logit_max = errors["jlens_logits_max_absolute_error"]
        score_abs = errors["relation_score_absolute_error"]
        passed = (
            residual_max <= RESIDUAL_ATOL
            and logit_max <= LOGIT_ATOL
            and score_abs <= SCORE_ATOL
        )
        checks.append(
            {
                "record_type": "suffix_independence",
                "prompt_id": prompt_id,
                "comparison": comparison,
                "position": role,
                "source_layer": layer,
                "residual_max_absolute_error": residual_max,
                "jlens_logits_max_absolute_error": logit_max,
                "relation_score_absolute_error": score_abs,
                "passed": passed,
            }
        )
        if not passed:
            raise SmokeFailure(
                f"suffix-independence failed: {prompt_id} {comparison} {role} L{layer}"
            )

    for group in prompt_groups.values():
        group.sort(key=lambda prompt: prompt["item_id"])
        for index, prompt in enumerate(group):
            other = group[(index + 1) % len(group)]
            for role in ("P_source", "P_bridge"):
                for layer in SOURCE_LAYERS:
                    compare(
                        prompt["prompt_id"],
                        "different_receiver_suffix",
                        role,
                        layer,
                        activation_cache[prompt["prompt_id"]][layer][role],
                        activation_cache[other["prompt_id"]][layer][role],
                        prompt["relation_id"],
                    )
            item = items[prompt["item_id"]]
            other_item = items[other["item_id"]]
            prefix_ids = prompt["token_ids"]
            first_ids = prefix_ids + item["lexemes"]["D"]["leading_space_token_ids"]
            second_ids = prefix_ids + other_item["lexemes"]["D"]["leading_space_token_ids"]
            positions = {
                role: prompt["role_positions"][role]
                for role in ("P_receiver", "P_apply")
            }
            first, second = _capture_two_suffixes(
                model, first_ids, second_ids, positions
            )
            for role in ("P_receiver", "P_apply"):
                for layer in SOURCE_LAYERS:
                    compare(
                        prompt["prompt_id"],
                        "different_answer_suffix",
                        role,
                        layer,
                        first[layer][role],
                        second[layer][role],
                        prompt["relation_id"],
                    )
        if len(checks) % 864 == 0:
            log.emit(
                "suffix_independence_progress",
                check_count=len(checks),
                wall_clock_seconds=time.perf_counter() - started,
            )
    return checks, {
        "stage": "suffix_independence",
        "status": "passed",
        "check_count": len(checks),
        "wall_clock_seconds": time.perf_counter() - started,
        "max_residual_error": max(check["residual_max_absolute_error"] for check in checks),
        "max_jlens_logits_error": max(check["jlens_logits_max_absolute_error"] for check in checks),
        "max_relation_score_error": max(check["relation_score_absolute_error"] for check in checks),
        "tolerances": {
            "residual": RESIDUAL_ATOL,
            "jlens_logits": LOGIT_ATOL,
            "relation_score": SCORE_ATOL,
        },
    }


def _input_control_pass(
    *,
    model: Any,
    lens: Any,
    prompts: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    activation_cache: dict[str, Any],
    alias_ids: dict[str, list[int]],
    main_records: list[dict[str, Any]],
    log: RunLog,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    records = []
    main_index = {
        record["prompt_id"]: record
        for record in main_records
        if record["lens_id"] == "semantic-100"
        and record["source_layer"] == PRIMARY_LAYER
        and record["position"] == "P_bridge"
        and record["variant"] == "jacobian"
    }
    jacobian = lens.jacobians[PRIMARY_LAYER].to(model.input_device)
    for prompt_index, prompt in enumerate(prompts):
        item = items[prompt["item_id"]]
        control_specs = [
            ("a_only", None, prompt["relation_id"]),
            ("b_only", None, prompt["relation_id"]),
            ("source_pair", None, prompt["relation_id"]),
            (
                "mismatched_pair",
                item["mismatched_pair_control"]["B"],
                prompt["relation_id"],
            ),
            ("reversed_pair", None, prompt["relation_id"]),
        ]
        control_specs.extend(
            ("same_a_relation_flip", flip["B"], flip["relation_id"])
            for flip in item["same_a_relation_flips"]
        )
        for control_type, replacement_b, expected_relation in control_specs:
            control = render_control_prompt(
                model.tokenizer,
                item,
                prompt["template_id"],
                control_type,
                replacement_b=replacement_b,
                expected_relation=expected_relation,
            )
            if control_type == "source_pair":
                expected_prefix = prompt["token_ids"][: prompt["role_positions"]["P_bridge"] + 1]
                if control["token_ids"] != expected_prefix:
                    raise SmokeFailure(f"source-pair prefix mismatch: {prompt['prompt_id']}")
            if control_type == "source_pair":
                # P_bridge is causally before C.  Reuse the frozen main-prompt
                # state after the equal-length suffix-independence gate instead
                # of comparing different sequence lengths, which can select
                # different BF16 attention kernels on CUDA.
                residual = activation_cache[prompt["prompt_id"]][PRIMARY_LAYER][
                    "P_bridge"
                ].float().to(model.input_device)
                evaluation_mode = "causal_main_prefix_reuse"
            else:
                captured = _capture_roles(
                    model,
                    control["token_ids"],
                    {"P_bridge": control["readout_position"]},
                    layers=(PRIMARY_LAYER,),
                )
                residual = captured[PRIMARY_LAYER]["P_bridge"].float().to(
                    model.input_device
                )
                evaluation_mode = "independent_control_forward"
            logits = model.unembed(residual @ jacobian.T).float()
            score = _score(
                logits,
                expected_relation,
                int(prompt["answer_token_id"]),
                alias_ids,
                model.tokenizer,
            )
            original_score = score["relation_scores"][prompt["relation_id"]]
            main = main_index[prompt["prompt_id"]]
            residual_error = None
            if control_type == "source_pair":
                residual_error = float(
                    (
                        residual.cpu()
                        - activation_cache[prompt["prompt_id"]][PRIMARY_LAYER]["P_bridge"].float()
                    )
                    .abs()
                    .max()
                )
            records.append(
                {
                    "record_type": "input_control",
                    "control_id": control["control_id"],
                    "control_type": control_type,
                    "prompt_id": prompt["prompt_id"],
                    "item_id": prompt["item_id"],
                    "relation_id": prompt["relation_id"],
                    "expected_relation": expected_relation,
                    "template_id": prompt["template_id"],
                    "source_layer": PRIMARY_LAYER,
                    "position": "P_bridge",
                    "lens_id": "semantic-100",
                    "variant": "jacobian",
                    "raw_prompt": control["raw_prompt"],
                    "token_ids": control["token_ids"],
                    "control_sha256": control["control_sha256"],
                    "evaluation_mode": evaluation_mode,
                    "original_relation_score": original_score,
                    "source_pair_residual_max_absolute_error": residual_error,
                    "main_predicted_relation": main["predicted_relation"],
                    "switch_success": (
                        main["predicted_relation"] == prompt["relation_id"]
                        and score["predicted_relation"] == expected_relation
                    )
                    if control_type == "same_a_relation_flip"
                    else None,
                    **score,
                }
            )
        if (prompt_index + 1) % 24 == 0:
            log.emit(
                "input_control_progress",
                completed_prompts=prompt_index + 1,
                total_prompts=len(prompts),
                control_records=len(records),
                wall_clock_seconds=time.perf_counter() - started,
            )
    return records, {
        "stage": "input_controls",
        "wall_clock_seconds": time.perf_counter() - started,
        "record_count": len(records),
        "source_pair_max_residual_error": max(
            record["source_pair_residual_max_absolute_error"] or 0.0
            for record in records
        ),
    }


def _aggregate_readout_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_records": len(rows),
        "n_items": len({row["item_id"] for row in rows}),
        "six_way_accuracy": statistics_mean(
            [float(row["six_way_correct"]) for row in rows]
        ),
        "macro_f1": macro_f1(
            [row["relation_id"] for row in rows],
            [row["predicted_relation"] for row in rows],
        ),
        "full_vocabulary_relation_mrr": statistics_mean(
            [row["relation_reciprocal_rank"] for row in rows]
        ),
        "median_relation_rank": float(
            np.median([row["minimum_relation_rank"] for row in rows])
        ),
        "mean_relation_margin": statistics_mean(
            [row["relation_margin"] for row in rows]
        ),
        "mean_correct_relation_score": statistics_mean(
            [row["correct_relation_score"] for row in rows]
        ),
        "relation_hit_at_10": statistics_mean(
            [float(row["relation_hit_at_10"]) for row in rows]
        ),
        "behavior_accuracy": statistics_mean(
            [float(row["behavior_correct"]) for row in rows]
        ),
        "relation_answer_logit_correlation": pearson_correlation(
            [row["correct_relation_score"] for row in rows],
            [row["answer_token_logit"] for row in rows],
        )
        if len(rows) >= 2
        else 0.0,
        "nan_count": sum(row["nan_count"] for row in rows),
        "inf_count": sum(row["inf_count"] for row in rows),
    }


def _group_slices(rows: list[dict[str, Any]]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    output = [("overall", "overall", rows)]
    output.extend(
        (
            "relation",
            relation_id,
            [row for row in rows if row["relation_id"] == relation_id],
        )
        for relation_id in RELATION_IDS
    )
    output.extend(
        (
            "template",
            template_id,
            [row for row in rows if row["template_id"] == template_id],
        )
        for template_id in TEMPLATE_IDS
    )
    return [(group_type, group, values) for group_type, group, values in output if values]


def _summarize_main(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bases: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        bases[
            (
                record["lens_id"],
                int(record["source_layer"]),
                record["position"],
                record["variant"],
            )
        ].append(record)
    summaries = []
    for (lens_id, layer, position, variant), base_rows in sorted(bases.items()):
        subsets = {
            "all": base_rows,
            "behavior_correct": [row for row in base_rows if row["behavior_correct"]],
            "behavior_incorrect": [
                row for row in base_rows if not row["behavior_correct"]
            ],
        }
        for subset, subset_rows in subsets.items():
            if not subset_rows:
                continue
            for group_type, group, rows in _group_slices(subset_rows):
                summaries.append(
                    {
                        "summary_type": "relation_readout",
                        "lens_id": lens_id,
                        "source_layer": layer,
                        "position": position,
                        "variant": variant,
                        "subset": subset,
                        "group_type": group_type,
                        "group": group,
                        **_aggregate_readout_rows(rows),
                    }
                )
    return summaries


def _summarize_behavior(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for group_type, group, rows in _group_slices(records):
        output.append(
            {
                "summary_type": "behavior",
                "lens_id": "final_model",
                "source_layer": 35,
                "position": "P_apply",
                "variant": "final_model",
                "subset": "all",
                "group_type": group_type,
                "group": group,
                "n_records": len(rows),
                "n_items": len({row["item_id"] for row in rows}),
                "exact_next_token_accuracy": statistics_mean(
                    [float(row["exact_next_token_correct"]) for row in rows]
                ),
                "answer_mrr": statistics_mean(
                    [row["answer_reciprocal_rank"] for row in rows]
                ),
                "median_answer_rank": float(
                    np.median([row["answer_token_rank"] for row in rows])
                ),
            }
        )
    return output


def _summarize_input_controls(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    control_types = sorted({record["control_type"] for record in records})
    for control_type in control_types:
        base = [record for record in records if record["control_type"] == control_type]
        for group_type, group, rows in _group_slices(base):
            output.append(
                {
                    "summary_type": "input_control",
                    "lens_id": "semantic-100",
                    "source_layer": PRIMARY_LAYER,
                    "position": "P_bridge",
                    "variant": "jacobian",
                    "subset": "all",
                    "control_type": control_type,
                    "group_type": group_type,
                    "group": group,
                    "n_records": len(rows),
                    "n_items": len({row["item_id"] for row in rows}),
                    "six_way_accuracy": statistics_mean(
                        [float(row["six_way_correct"]) for row in rows]
                    ),
                    "mean_relation_margin": statistics_mean(
                        [row["relation_margin"] for row in rows]
                    ),
                    "mean_correct_relation_score": statistics_mean(
                        [row["correct_relation_score"] for row in rows]
                    ),
                    "mean_original_relation_score": statistics_mean(
                        [row["original_relation_score"] for row in rows]
                    ),
                    "switch_success_rate": statistics_mean(
                        [float(row["switch_success"]) for row in rows]
                    )
                    if control_type == "same_a_relation_flip"
                    else None,
                }
            )
    return output


def _item_means(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["item_id"]].append(float(row[metric]))
    return {
        item_id: statistics_mean(values) for item_id, values in sorted(grouped.items())
    }


def _main_bootstrap(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    semantic = [
        record for record in records if record["lens_id"] == "semantic-100"
    ]
    configurations = [(PRIMARY_LAYER, "P_bridge"), (PRIMARY_LAYER, "P_apply")]
    configurations.extend(
        (layer, position)
        for layer in (12, 24)
        for position in ROLE_NAMES
    )
    metrics = (
        ("six_way_correct", "six_way_accuracy"),
        ("relation_margin", "relation_margin"),
        ("relation_reciprocal_rank", "relation_mrr"),
    )
    output = []
    for layer, position in configurations:
        config_rows = [
            row
            for row in semantic
            if row["source_layer"] == layer and row["position"] == position
        ]
        candidate_all = [row for row in config_rows if row["variant"] == "jacobian"]
        for group_type, group, candidate_group in _group_slices(candidate_all):
            prompt_ids = {row["prompt_id"] for row in candidate_group}
            for baseline in (*DESTRUCTIVE_CONTROLS, "vanilla_logit_lens"):
                baseline_group = [
                    row
                    for row in config_rows
                    if row["variant"] == baseline and row["prompt_id"] in prompt_ids
                ]
                for metric, metric_label in metrics:
                    candidate_items = _item_means(candidate_group, metric)
                    baseline_items = _item_means(baseline_group, metric)
                    item_ids = sorted(set(candidate_items) & set(baseline_items))
                    output.append(
                        {
                            "source_layer": layer,
                            "position": position,
                            "candidate": "jacobian",
                            "baseline": baseline,
                            "metric": metric_label,
                            "group_type": group_type,
                            "group": group,
                            "n_items": len(item_ids),
                            "primary_comparison": layer == 34 and position == "P_bridge",
                            **relation_bootstrap(
                                [candidate_items[item_id] for item_id in item_ids],
                                [baseline_items[item_id] for item_id in item_ids],
                                seed_key=(
                                    f"main|{layer}|{position}|{baseline}|{metric}|"
                                    f"{group_type}|{group}"
                                ),
                            ),
                        }
                    )
    return output


def _input_control_diagnostics(
    main_records: list[dict[str, Any]], control_records: list[dict[str, Any]]
) -> dict[str, Any]:
    main = {
        record["prompt_id"]: record
        for record in main_records
        if record["lens_id"] == "semantic-100"
        and record["source_layer"] == PRIMARY_LAYER
        and record["position"] == "P_bridge"
        and record["variant"] == "jacobian"
    }
    comparisons = []
    for control_type in INPUT_CONTROLS:
        controls = [
            record for record in control_records if record["control_type"] == control_type
        ]
        relation_groups = ["overall", *RELATION_IDS]
        for group in relation_groups:
            selected = [
                record
                for record in controls
                if group == "overall" or record["relation_id"] == group
            ]
            forward_by_item: dict[str, list[float]] = defaultdict(list)
            control_by_item: dict[str, list[float]] = defaultdict(list)
            for control in selected:
                forward_by_item[control["item_id"]].append(
                    main[control["prompt_id"]]["correct_relation_score"]
                )
                control_by_item[control["item_id"]].append(
                    control["original_relation_score"]
                )
            item_ids = sorted(set(forward_by_item) & set(control_by_item))
            if not item_ids:
                continue
            comparisons.append(
                {
                    "control_type": control_type,
                    "group": group,
                    "metric": "forward_minus_control_original_relation_score",
                    "n_items": len(item_ids),
                    **relation_bootstrap(
                        [statistics_mean(forward_by_item[item_id]) for item_id in item_ids],
                        [statistics_mean(control_by_item[item_id]) for item_id in item_ids],
                        seed_key=f"input|{control_type}|{group}",
                    ),
                }
            )
    flips = [
        record
        for record in control_records
        if record["control_type"] == "same_a_relation_flip"
    ]
    flip_summary = {
        "n_records": len(flips),
        "n_items": len({record["item_id"] for record in flips}),
        "expected_relation_accuracy": statistics_mean(
            [float(record["six_way_correct"]) for record in flips]
        ),
        "switch_success_rate": statistics_mean(
            [float(record["switch_success"]) for record in flips]
        ),
        "by_expected_relation": {
            relation_id: {
                "n": len(values),
                "accuracy": statistics_mean(
                    [float(record["six_way_correct"]) for record in values]
                ),
                "switch_success_rate": statistics_mean(
                    [float(record["switch_success"]) for record in values]
                ),
            }
            for relation_id in RELATION_IDS
            if (
                values := [
                    record
                    for record in flips
                    if record["expected_relation"] == relation_id
                ]
            )
        },
    }
    reversal = {
        comparison["group"]: comparison
        for comparison in comparisons
        if comparison["control_type"] == "reversed_pair"
    }
    return {
        "paired_comparisons": comparisons,
        "same_a_relation_flip": flip_summary,
        "reversal": {
            "asymmetric_relations": {
                relation_id: reversal[relation_id]
                for relation_id in ASYMMETRIC_RELATIONS
            },
            "symmetric_relations": {
                relation_id: reversal[relation_id]
                for relation_id in SYMMETRIC_RELATIONS
            },
        },
    }


def _one_sample_margin_intervals(main_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        record
        for record in main_records
        if record["lens_id"] == "semantic-100"
        and record["source_layer"] == PRIMARY_LAYER
        and record["position"] == "P_bridge"
        and record["variant"] == "jacobian"
    ]
    output = []
    for relation_id in RELATION_IDS:
        selected = [row for row in rows if row["relation_id"] == relation_id]
        by_item = _item_means(selected, "relation_margin")
        item_ids = sorted(by_item)
        output.append(
            {
                "relation_id": relation_id,
                "n_items": len(item_ids),
                **relation_bootstrap(
                    [by_item[item_id] for item_id in item_ids],
                    [0.0] * len(item_ids),
                    seed_key=f"margin-zero|{relation_id}",
                ),
            }
        )
    return output


def _shard_sensitivity(main_records: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [
        record
        for record in main_records
        if record["source_layer"] == PRIMARY_LAYER
        and record["position"] == "P_bridge"
        and record["variant"] == "jacobian"
    ]
    by_lens: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in selected:
        by_lens[record["lens_id"]].append(record)
    reference = {
        record["prompt_id"]: record for record in by_lens["semantic-100"]
    }
    shard_rows = []
    for lens_id in sorted(key for key in by_lens if key.startswith("semantic-shard")):
        rows = by_lens[lens_id]
        ordered = sorted(rows, key=lambda record: record["prompt_id"])
        shard_rows.append(
            {
                "lens_id": lens_id,
                "classification_accuracy": statistics_mean(
                    [float(row["six_way_correct"]) for row in rows]
                ),
                "mean_relation_margin": statistics_mean(
                    [row["relation_margin"] for row in rows]
                ),
                "target_rank_spearman_vs_100": rank_correlation(
                    [row["minimum_relation_rank"] for row in ordered],
                    [reference[row["prompt_id"]]["minimum_relation_rank"] for row in ordered],
                ),
                "margin_direction_matches_100": (
                    statistics_mean([row["relation_margin"] for row in rows])
                    * statistics_mean(
                        [reference[row["prompt_id"]]["relation_margin"] for row in rows]
                    )
                    >= 0
                ),
            }
        )
    return {
        "shards": shard_rows,
        "all_margin_directions_consistent": all(
            row["margin_direction_matches_100"] for row in shard_rows
        ),
        "accuracy_population_std": float(
            np.std([row["classification_accuracy"] for row in shard_rows])
        ),
        "margin_population_std": float(
            np.std([row["mean_relation_margin"] for row in shard_rows])
        ),
    }


def _dynamic_analysis(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for layer in SOURCE_LAYERS:
        for variant in MATRIX_VARIANTS:
            rows = {
                row["position"]: row
                for row in summaries
                if row["summary_type"] == "relation_readout"
                and row["lens_id"] == "semantic-100"
                and row["source_layer"] == layer
                and row["variant"] == variant
                and row["subset"] == "all"
                and row["group_type"] == "overall"
            }
            if set(rows) != set(ROLE_NAMES):
                continue
            output.append(
                {
                    "source_layer": layer,
                    "variant": variant,
                    "positions": {
                        role: {
                            "mean_correct_relation_score": rows[role][
                                "mean_correct_relation_score"
                            ],
                            "mean_relation_margin": rows[role]["mean_relation_margin"],
                            "six_way_accuracy": rows[role]["six_way_accuracy"],
                        }
                        for role in ROLE_NAMES
                    },
                    "bridge_minus_source_margin": rows["P_bridge"][
                        "mean_relation_margin"
                    ]
                    - rows["P_source"]["mean_relation_margin"],
                    "apply_minus_bridge_margin": rows["P_apply"][
                        "mean_relation_margin"
                    ]
                    - rows["P_bridge"]["mean_relation_margin"],
                }
            )
    return output


def _classify(
    bootstrap: list[dict[str, Any]],
    margin_intervals: list[dict[str, Any]],
    input_diagnostics: dict[str, Any],
    shard_sensitivity: dict[str, Any],
    suffix: dict[str, Any],
) -> dict[str, Any]:
    primary_margin = [
        row
        for row in bootstrap
        if row["primary_comparison"]
        and row["group_type"] == "overall"
        and row["metric"] == "relation_margin"
    ]
    destructive_separation = all(
        row["ci95_low"] > 0
        for row in primary_margin
        if row["baseline"] in DESTRUCTIVE_CONTROLS
    )
    positive_relations = [
        row["relation_id"] for row in margin_intervals if row["ci95_low"] > 0
    ]
    comparison_index = {
        (row["control_type"], row["group"]): row
        for row in input_diagnostics["paired_comparisons"]
    }
    a_b_not_explanatory = all(
        comparison_index[(control, "overall")]["ci95_low"] > 0
        for control in ("a_only", "b_only")
    )
    asymmetric_deltas = [
        input_diagnostics["reversal"]["asymmetric_relations"][relation_id][
            "paired_mean_difference"
        ]
        for relation_id in ASYMMETRIC_RELATIONS
    ]
    antonym_delta = input_diagnostics["reversal"]["symmetric_relations"]["antonym"][
        "paired_mean_difference"
    ]
    asymmetric_positive_count = sum(delta > 0 for delta in asymmetric_deltas)
    reversal_pattern = (
        statistics_mean(asymmetric_deltas) > 0
        and asymmetric_positive_count >= 4
        and statistics_mean(asymmetric_deltas) > abs(antonym_delta)
    )
    same_a = input_diagnostics["same_a_relation_flip"]
    flip_by_relation = same_a["by_expected_relation"]

    def flip_family_passes(relation_ids: tuple[str, ...]) -> bool:
        return all(
            flip_by_relation[relation_id]["accuracy"] > 1 / len(RELATION_IDS)
            and flip_by_relation[relation_id]["switch_success_rate"] > 0
            for relation_id in relation_ids
        )

    verb_flip_passes = flip_family_passes(("past", "gerund"))
    adjective_flip_passes = flip_family_passes(
        ("comparative", "superlative", "antonym")
    )
    same_a_switch = verb_flip_passes and adjective_flip_passes
    template_separation = sum(
        all(
            row["ci95_low"] > 0
            for row in bootstrap
            if row["primary_comparison"]
            and row["group_type"] == "template"
            and row["group"] == template_id
            and row["metric"] == "relation_margin"
            and row["baseline"] in DESTRUCTIVE_CONTROLS
        )
        for template_id in TEMPLATE_IDS
    )
    checks = {
        "suffix_independence_passed": suffix["status"] == "passed",
        "l34_bridge_beats_all_destructive_controls": destructive_separation,
        "relations_with_positive_margin_ci": positive_relations,
        "at_least_four_positive_relation_families": len(positive_relations) >= 4,
        "signal_at_bridge_or_earlier": destructive_separation,
        "same_a_flip_above_six_way_chance": same_a_switch,
        "verb_same_a_flip_passed": verb_flip_passes,
        "adjective_same_a_flip_passed": adjective_flip_passes,
        "a_only_and_b_only_do_not_explain_main_score": a_b_not_explanatory,
        "asymmetric_vs_antonym_reversal_pattern": reversal_pattern,
        "asymmetric_reversal_positive_relation_count": asymmetric_positive_count,
        "mean_asymmetric_forward_minus_reversed_score": statistics_mean(
            asymmetric_deltas
        ),
        "antonym_forward_minus_reversed_score": antonym_delta,
        "all_shard_margin_directions_consistent": shard_sensitivity[
            "all_margin_directions_consistent"
        ],
        "templates_with_destructive_control_separation": template_separation,
        "not_single_template_driven": template_separation >= 2,
    }
    severe_confound = (
        not checks["suffix_independence_passed"]
        or not destructive_separation
        or not same_a_switch
        or not a_b_not_explanatory
        or not reversal_pattern
    )
    go = all(
        (
            checks["suffix_independence_passed"],
            destructive_separation,
            checks["at_least_four_positive_relation_families"],
            same_a_switch,
            a_b_not_explanatory,
            reversal_pattern,
            checks["all_shard_margin_directions_consistent"],
            checks["not_single_template_driven"],
        )
    )
    classification = (
        "GO TO CAUSAL PILOT"
        if go
        else "NO-GO / CONFOUND"
        if severe_confound
        else "INCONCLUSIVE"
    )
    return {
        "classification": classification,
        "checks": checks,
        "scope": "relation readout only; no causal intervention was performed",
        "rule_note": (
            "The classification applies the preregistered qualitative gates using "
            "paired 95% CIs, six-way chance, and multi-template/shard direction checks."
        ),
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parse_args()
    if args.bootstrap_samples != BOOTSTRAP_SAMPLES:
        raise SmokeFailure("the frozen pilot requires exactly 10,000 bootstrap samples")
    if len(args.shard_lens_path) != 4 or len(args.shard_manifest) != 4:
        raise SmokeFailure("exactly four shard lenses and manifests are required")
    started = time.perf_counter()
    model_path = _resolve_model_path(args.model_path)
    data_paths = [
        args.benchmark.expanduser().resolve(),
        args.aliases.expanduser().resolve(),
        args.prompts.expanduser().resolve(),
        args.benchmark.expanduser().resolve().with_name("relation_readout_pilot_review.md"),
    ]
    pre_run = _verify_pre_run_commit(args.pre_run_commit, data_paths)
    benchmark = _load_json(data_paths[0])
    aliases = _load_json(data_paths[1])
    prompt_manifest = _load_json(data_paths[2])
    log = RunLog()
    manifest_path = args.manifest_path.expanduser().resolve()
    log_path = args.log_path.expanduser().resolve()
    try:
        fingerprints = _model_fingerprints(model_path)
        _, model, model_metadata = _load_model(model_path)
        if fingerprints["tokenizer"]["sha256"] != aliases["tokenizer_sha256"]:
            raise SmokeFailure("runtime tokenizer fingerprint differs from frozen aliases")
        static_validation = validate_frozen_relation_data(
            benchmark, aliases, prompt_manifest, tokenizer=model.tokenizer
        )
        lens_manifest = args.lens_manifest.expanduser().resolve()
        lens = _load_lens(
            args.lens_path.expanduser().resolve(), lens_manifest, "semantic-100"
        )
        shard_lenses = {}
        for index, (path, shard_manifest) in enumerate(
            zip(args.shard_lens_path, args.shard_manifest, strict=True)
        ):
            shard_id = f"semantic-shard-{index:02d}"
            shard_lenses[shard_id] = _load_lens(
                path.expanduser().resolve(),
                shard_manifest.expanduser().resolve(),
                shard_id,
            )
        if lens.source_layers != list(SOURCE_LAYERS) or lens.d_model != 2560:
            raise SmokeFailure("unexpected 100-prompt lens layout")
        controls = _prepare_matrix_controls(lens, model.input_device)
        items = {item["item_id"]: item for item in benchmark["items"]}
        prompts = prompt_manifest["prompts"]
        alias_ids = _alias_ids(aliases)
        main_records, behavior_records, activations, main_meta = _main_forward_pass(
            model=model,
            lens=lens,
            shard_lenses=shard_lenses,
            controls=controls,
            prompts=prompts,
            items=items,
            alias_ids=alias_ids,
            log=log,
        )
        suffix_records, suffix_diagnostics = _suffix_independence(
            model=model,
            lens=lens,
            prompts=prompts,
            items=items,
            activation_cache=activations,
            alias_ids=alias_ids,
            log=log,
        )
        control_records, control_resources = _input_control_pass(
            model=model,
            lens=lens,
            prompts=prompts,
            items=items,
            activation_cache=activations,
            alias_ids=alias_ids,
            main_records=main_records,
            log=log,
        )
        summaries = [
            *_summarize_behavior(behavior_records),
            *_summarize_main(main_records),
            *_summarize_input_controls(control_records),
        ]
        bootstrap = _main_bootstrap(main_records)
        margin_intervals = _one_sample_margin_intervals(main_records)
        input_diagnostics = _input_control_diagnostics(
            main_records, control_records
        )
        shard_diagnostics = _shard_sensitivity(main_records)
        dynamic = _dynamic_analysis(summaries)
        decision = _classify(
            bootstrap,
            margin_intervals,
            input_diagnostics,
            shard_diagnostics,
            suffix_diagnostics,
        )
        all_records = [
            *behavior_records,
            *main_records,
            *control_records,
            *suffix_records,
        ]
        output_jsonl = args.output_jsonl.expanduser().resolve()
        summary_csv = args.summary_csv.expanduser().resolve()
        _write_jsonl(output_jsonl, all_records)
        _write_csv(summary_csv, summaries)
        manifest = {
            "schema_version": 1,
            "status": "passed",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "command": [sys.executable, *sys.argv],
            "git": _git_state(),
            "pre_run_data": pre_run,
            "model_path": str(model_path),
            "model_metadata": model_metadata,
            "model_fingerprints": fingerprints,
            "static_validation": static_validation,
            "benchmark_definition_sha256": benchmark["definition_sha256"],
            "alias_definition_sha256": aliases["definition_sha256"],
            "prompt_definition_sha256": prompt_manifest["definition_sha256"],
            "alias_coverage": {
                relation_id: aliases["relations"][relation_id]["primary_token_ids"]
                for relation_id in RELATION_IDS
            },
            "lens_paths": {
                "semantic-100": str(args.lens_path.expanduser().resolve()),
                **{
                    f"semantic-shard-{index:02d}": str(path.expanduser().resolve())
                    for index, path in enumerate(args.shard_lens_path)
                },
            },
            "control_seeds": CONTROL_SEEDS,
            "behavior_summary": [
                row for row in summaries if row["summary_type"] == "behavior"
            ],
            "summary": summaries,
            "paired_bootstrap": bootstrap,
            "relation_margin_vs_zero": margin_intervals,
            "input_control_diagnostics": input_diagnostics,
            "suffix_independence": suffix_diagnostics,
            "dynamic_analysis": dynamic,
            "shard_sensitivity": shard_diagnostics,
            "go_no_go": decision,
            "record_counts": dict(Counter(record["record_type"] for record in all_records)),
            "resources": [main_meta["resources"], control_resources],
            "total_wall_clock_seconds": time.perf_counter() - started,
            "outputs": {
                "jsonl": str(output_jsonl),
                "jsonl_sha256": file_sha256(output_jsonl),
                "summary_csv": str(summary_csv),
                "summary_csv_sha256": file_sha256(summary_csv),
                "manifest": str(manifest_path),
                "log": str(log_path),
            },
        }
        _write_manifest(manifest_path, manifest)
        log.emit(
            "relation_readout_complete",
            classification=decision["classification"],
            record_counts=manifest["record_counts"],
            total_wall_clock_seconds=time.perf_counter() - started,
        )
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
