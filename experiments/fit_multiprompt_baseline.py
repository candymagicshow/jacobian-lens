"""Run the fixed five-prompt, three-layer Qwen3-4B engineering baseline."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch

import jlens
from experiments.compute_single_jacobian import (
    RunLog,
    _config_file_hash,
    _load_model,
)
from experiments.multiprompt_utils import (
    CUDA_RESERVED_LIMIT_BYTES,
    compact_matrix_statistics,
    compare_lenses,
    compute_prompt_jacobians,
    estimator_provenance_defaults,
    fit_with_provenance,
    measure_direct_rows,
    merge_experiment_lenses,
    ordered_fp32_mean,
    shard_provenance,
    tensor_sha256,
    validate_frozen_corpus,
    validate_lens_equivalence,
)
from experiments.single_jacobian_utils import (
    SELECTED_DIMENSIONS,
    ProgressCapture,
    compare_selected_rows,
    compare_vector_rows,
    position_policy,
)
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    SmokeFailure,
    _git_state,
    _model_fingerprints,
    _resolve_model_path,
    _write_manifest,
)
from jlens.lens import JacobianLens

DEFAULT_CORPUS = Path("data/baseline/five_equal_length_prompts.json")
DEFAULT_LONG_PATH_MANIFEST = Path(
    "artifacts/manifests/qwen3_4b_long_path_jacobian.json"
)
DEFAULT_MANIFEST = Path("artifacts/manifests/qwen3_4b_five_prompt_fit.json")
SOURCE_LAYERS = [12, 24, 34]
TARGET_LAYER = 35
DIM_BATCH = 4
MAX_SEQ_LEN = 64
SKIP_FIRST = 16


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--corpus-path", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--long-path-manifest", type=Path, default=DEFAULT_LONG_PATH_MANIFEST
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args(argv)


def _measure_fit(
    model: jlens.LensModel,
    operation: Callable[[], JacobianLens],
    *,
    label: str,
) -> tuple[JacobianLens, dict[str, Any]]:
    logger = logging.getLogger("jlens.fitting")
    old_level = logger.level
    progress = ProgressCapture(
        dim_batch=DIM_BATCH,
        d_model=model.d_model,
        max_reserved_bytes=CUDA_RESERVED_LIMIT_BYTES,
    )
    logger.addHandler(progress)
    logger.setLevel(logging.DEBUG)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    captured_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            lens = operation()
            captured_warnings = [str(record.message) for record in records]
    finally:
        logger.removeHandler(progress)
        logger.setLevel(old_level)
    resource = {
        "label": label,
        "wall_clock_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_peak_rss_bytes": max(
            progress.peak_rss_bytes, psutil.Process().memory_info().rss
        ),
        "warnings": captured_warnings,
        "cpu_gpu_offload": False,
        "progress": progress.events,
    }
    if resource["cuda_peak_reserved_bytes"] > CUDA_RESERVED_LIMIT_BYTES:
        raise SmokeFailure(f"{label}: CUDA reserved memory exceeded 14 GiB")
    return lens, resource


def _validate_fit_lens(lens: JacobianLens, *, n_prompts: int) -> None:
    if lens.source_layers != SOURCE_LAYERS:
        raise SmokeFailure(f"wrong source layers: {lens.source_layers}")
    if lens.n_prompts != n_prompts:
        raise SmokeFailure(f"expected {n_prompts} prompts, got {lens.n_prompts}")
    if lens.d_model != 2560:
        raise SmokeFailure(f"wrong hidden size {lens.d_model}")
    for layer, matrix in lens.jacobians.items():
        if matrix.shape != (2560, 2560):
            raise SmokeFailure(f"L{layer} has wrong shape {matrix.shape}")
        if matrix.dtype != torch.float32 or matrix.device.type != "cpu":
            raise SmokeFailure(f"L{layer} is not CPU FP32")
        if not torch.isfinite(matrix).all() or torch.count_nonzero(matrix) == 0:
            raise SmokeFailure(f"L{layer} is non-finite or all zero")


def _pairwise_rows(
    candidate: dict[int, torch.Tensor], reference: dict[int, torch.Tensor]
) -> dict[str, Any]:
    return {
        str(dimension): compare_vector_rows(candidate[dimension], reference[dimension])
        for dimension in SELECTED_DIMENSIONS
    }


def _validate_e0_full_match(comparisons: dict[str, dict[str, Any]]) -> None:
    for dimension, metrics in comparisons.items():
        if (
            not metrics["all_finite"]
            or metrics["relative_l2_error"] > 1e-6
            or metrics["cosine_similarity"] < 0.999999
        ):
            raise SmokeFailure(
                f"E0 db4 direct row {dimension} does not match saved full matrix"
            )


def _build_provenance(
    *,
    model_path: Path,
    fingerprints: dict[str, Any],
    corpus: dict[str, Any],
    corpus_path: Path,
    corpus_hash: str,
    git_commit: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": "qwen3_4b_five_prompt_l12_l24_l34_to_l35",
        "model_id_or_path": str(model_path),
        "model_files_sha256": fingerprints["model"]["sha256"],
        "model_config_sha256": _config_file_hash(fingerprints),
        "tokenizer_sha256": fingerprints["tokenizer"]["sha256"],
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_hash,
        "prompt_ids": [entry["prompt_id"] for entry in corpus["prompts"]],
        "prompt_raw_text_sha256": [
            entry["raw_text_sha256"] for entry in corpus["prompts"]
        ],
        "prompt_token_ids_sha256": [
            entry["token_ids_sha256"] for entry in corpus["prompts"]
        ],
        "prompt_token_ids": [entry["token_ids"] for entry in corpus["prompts"]],
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "position_policy": corpus["tokenizer_policy"],
        "git_commit": git_commit,
        **estimator_provenance_defaults(),
    }


def _checkpoint_rejection_tests(
    model: jlens.LensModel,
    prompts: list[str],
    checkpoint_path: Path,
    expected: dict[str, Any],
) -> dict[str, bool]:
    mutations: dict[str, Callable[[dict[str, Any]], None]] = {
        "model_fingerprint": lambda value: value.__setitem__(
            "model_files_sha256", "0" * 64
        ),
        "tokenizer_fingerprint": lambda value: value.__setitem__(
            "tokenizer_sha256", "0" * 64
        ),
        "corpus_hash": lambda value: value.__setitem__("corpus_sha256", "0" * 64),
        "prompt_order": lambda value: value.__setitem__(
            "prompt_ids", list(reversed(value["prompt_ids"]))
        ),
        "token_ids": lambda value: value["prompt_token_ids"][0].__setitem__(0, -1),
        "source_layers": lambda value: value.__setitem__("source_layers", [24, 34]),
        "target_layer": lambda value: value.__setitem__("target_layer", 34),
        "max_seq_len": lambda value: value.__setitem__("max_seq_len", 63),
        "skip_first": lambda value: value.__setitem__("skip_first", 15),
        "dim_batch": lambda value: value.__setitem__("dim_batch", 2),
        "target_reduction": lambda value: value.__setitem__(
            "target_reduction", "mean"
        ),
        "source_reduction": lambda value: value.__setitem__(
            "source_reduction", "sum"
        ),
        "dtype": lambda value: value.__setitem__("model_dtype", "torch.float16"),
        "estimator_version": lambda value: value.__setitem__(
            "estimator_version", "wrong"
        ),
    }
    results: dict[str, bool] = {}
    for name, mutate in mutations.items():
        bad = copy.deepcopy(expected)
        mutate(bad)
        rejected = False
        try:
            fit_with_provenance(
                model,
                prompts,
                provenance=bad,
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
                checkpoint_path=checkpoint_path,
                resume=True,
            )
        except ValueError:
            rejected = True
        if not rejected:
            raise SmokeFailure(f"checkpoint accepted mismatched {name}")
        results[name] = rejected
    return results


def _merge_rejection_tests(
    shard_a: JacobianLens,
    shard_b: JacobianLens,
    expected: dict[str, Any],
) -> dict[str, bool]:
    wrong_values = {
        "model_files_sha256": "0" * 64,
        "tokenizer_sha256": "0" * 64,
        "corpus_sha256": "0" * 64,
        "target_layer": 34,
        "source_layers": [24, 34],
        "dim_batch": 2,
        "target_reduction": "mean",
        "source_reduction": "sum",
    }
    results: dict[str, bool] = {}
    for field, wrong_value in wrong_values.items():
        bad = JacobianLens(
            shard_a.jacobians,
            n_prompts=shard_a.n_prompts,
            d_model=shard_a.d_model,
            provenance={**copy.deepcopy(shard_a.provenance), field: wrong_value},
        )
        rejected = False
        try:
            merge_experiment_lenses(
                [bad, shard_b], expected_provenance=expected
            )
        except ValueError:
            rejected = True
        if not rejected:
            raise SmokeFailure(f"merge accepted mismatched {field}")
        results[field] = rejected
    missing_expected_rejected = False
    try:
        merge_experiment_lenses(
            [shard_a, shard_b], expected_provenance=None
        )
    except ValueError:
        missing_expected_rejected = True
    if not missing_expected_rejected:
        raise SmokeFailure("merge accepted missing expected provenance")
    results["missing_expected_provenance"] = missing_expected_rejected
    return results


def _validate_fp16(result: dict[str, Any]) -> None:
    if (
        result["source_layers"] != SOURCE_LAYERS
        or result["target_layer"] != TARGET_LAYER
        or result["n_prompts"] != 5
        or not result["metadata_preserved"]
        or not result["missing_expected_provenance_rejected"]
        or not all(result["provenance_mismatch_rejections"].values())
    ):
        raise SmokeFailure("independent load metadata/provenance validation failed")
    for layer, metrics in result["matrix_round_trip"].items():
        if (
            not metrics["all_finite"]
            or metrics["relative_frobenius_error"] > 0.001
            or metrics["flattened_cosine_similarity"] < 0.999999
        ):
            raise SmokeFailure(f"FP16 round-trip failed for L{layer}")
    for layer, vectors in result["fixed_residual_vector_transport"].items():
        for index, metrics in vectors.items():
            if (
                not metrics["all_finite"]
                or metrics["relative_l2_error"] > 0.001
                or metrics["cosine_similarity"] < 0.999999
            ):
                raise SmokeFailure(
                    f"FP16 residual transport failed for L{layer} vector {index}"
                )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    total_started = time.perf_counter()
    model_path = _resolve_model_path(args.model_path)
    corpus_path = args.corpus_path.expanduser().resolve()
    long_manifest_path = args.long_path_manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = args.manifest_path.expanduser().resolve()
    log_path = output_dir / "logs" / "qwen3_4b_five_prompt_fit.txt"
    log = RunLog()
    resolved = {
        "model_path": str(model_path),
        "corpus_path": str(corpus_path),
        "long_path_manifest": str(long_manifest_path),
        "dtype": "torch.bfloat16",
        "device": "cuda:0",
        "compile": False,
        "device_map": None,
        "local_files_only": True,
        "force_bos": False,
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "dim_batch": DIM_BATCH,
        "max_seq_len": MAX_SEQ_LEN,
        "skip_first": SKIP_FIRST,
        "manifest_path": str(manifest_path),
    }
    log.emit("resolved_configuration", **resolved)
    try:
        fingerprints = _model_fingerprints(model_path)
        config, model, model_metadata = _load_model(model_path)
        if model.n_layers != 36 or model.d_model != 2560:
            raise SmokeFailure("model is not the validated Qwen3-4B layout")
        git_state = _git_state()

        phase_e1_started = time.perf_counter()
        corpus, prompts, corpus_hash = validate_frozen_corpus(
            corpus_path, model.tokenizer
        )
        phase_e1 = {
            "status": "passed",
            "corpus_sha256": corpus_hash,
            "prompt_ids": [entry["prompt_id"] for entry in corpus["prompts"]],
            "token_counts": [entry["token_count"] for entry in corpus["prompts"]],
            "token_ids_match": True,
            "wall_clock_seconds": time.perf_counter() - phase_e1_started,
            "process_rss_bytes": psutil.Process().memory_info().rss,
            "artifact_size_bytes": corpus_path.stat().st_size,
        }
        log.emit("phase_e1_frozen_corpus", result=phase_e1)
        provenance = _build_provenance(
            model_path=model_path,
            fingerprints=fingerprints,
            corpus=corpus,
            corpus_path=corpus_path,
            corpus_hash=corpus_hash,
            git_commit=git_state["commit"],
        )

        long_manifest = json.loads(long_manifest_path.read_text(encoding="utf-8"))
        if long_manifest.get("status") != "passed":
            raise SmokeFailure("long-path manifest is not passed")
        if long_manifest["provenance"]["model_files_sha256"] != provenance[
            "model_files_sha256"
        ]:
            raise SmokeFailure("E0 model differs from saved long-path baseline")
        e0_prompt = long_manifest["resolved_configuration"]["prompt"]
        e0_input_ids = model.tokenizer(
            e0_prompt, return_tensors="pt"
        ).input_ids.to(model.input_device)
        if e0_input_ids[0].tolist() != long_manifest["token_ids"]:
            raise SmokeFailure("E0 prompt token IDs changed")
        e0_policy = position_policy(e0_input_ids.shape[1], SKIP_FIRST)
        if e0_policy != long_manifest["position_policy"]:
            raise SmokeFailure("E0 position policy changed")
        full_artifact_path = Path(
            long_manifest["artifacts"]["fp32_dim_batch_4"]["path"]
        )
        full_artifact = torch.load(
            full_artifact_path, map_location="cpu", weights_only=True
        )
        if full_artifact["provenance"] != long_manifest["provenance"]:
            raise SmokeFailure("saved L24 full matrix provenance mismatch")
        full_matrix = full_artifact["jacobian"].float()
        e0_rows: dict[int, dict[int, torch.Tensor]] = {}
        e0_resources: dict[str, Any] = {}
        for replication in (1, 2, 4):
            rows, resource = measure_direct_rows(
                model,
                e0_input_ids,
                source_layer=24,
                target_layer=35,
                source_positions=e0_policy["source_positions"],
                target_positions=e0_policy["target_positions"],
                output_dimensions=SELECTED_DIMENSIONS,
                batch_replication=replication,
            )
            e0_rows[replication] = rows
            e0_resources[str(replication)] = resource
        e0_full_comparison = compare_selected_rows(full_matrix, e0_rows[4])
        _validate_e0_full_match(e0_full_comparison)
        e0_pairwise = {
            "db1_vs_db2": _pairwise_rows(e0_rows[2], e0_rows[1]),
            "db1_vs_db4": _pairwise_rows(e0_rows[4], e0_rows[1]),
            "db2_vs_db4": _pairwise_rows(e0_rows[4], e0_rows[2]),
        }
        phase_e0 = {
            "status": "passed",
            "dimensions": SELECTED_DIMENSIONS,
            "db4_direct_vs_saved_db4_full": e0_full_comparison,
            "pairwise_direct_rows": e0_pairwise,
            "resources": e0_resources,
            "decision": "freeze_dim_batch_4",
            "attribution": "batch_replication_dependent_bf16_numerical_path",
        }
        log.emit("phase_e0_batch_attribution", result=phase_e0)

        first_ids = model.tokenizer(
            prompts[0], return_tensors="pt"
        ).input_ids.to(model.input_device)
        e2_rows, e2_resource = measure_direct_rows(
            model,
            first_ids,
            source_layer=12,
            target_layer=35,
            source_positions=list(range(16, 44)),
            target_positions=list(range(16, 44)),
            output_dimensions=SELECTED_DIMENSIONS,
            batch_replication=4,
        )
        phase_e2 = {
            "status": "passed",
            "prompt_id": corpus["prompts"][0]["prompt_id"],
            "source_layer": 12,
            "target_layer": 35,
            "dimensions": SELECTED_DIMENSIONS,
            "row_statistics": {
                str(dimension): {
                    "min": row.min().item(),
                    "max": row.max().item(),
                    "mean": row.mean().item(),
                    "standard_deviation": row.std(unbiased=False).item(),
                    "l2_norm": row.norm().item(),
                    "nonzero_fraction": (row != 0).float().mean().item(),
                    "all_finite": bool(torch.isfinite(row).all()),
                }
                for dimension, row in e2_rows.items()
            },
            "resources": e2_resource,
            "unexpected_offload": False,
        }
        log.emit("phase_e2_l12_preflight", result=phase_e2)

        direct_lens, direct_resource = _measure_fit(
            model,
            lambda: fit_with_provenance(
                model,
                prompts,
                provenance=provenance,
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
            ),
            label="direct_fit_all_five",
        )
        _validate_fit_lens(direct_lens, n_prompts=5)
        direct_statistics = {
            str(layer): compact_matrix_statistics(matrix)
            for layer, matrix in direct_lens.jacobians.items()
        }
        phase_e3 = {
            "status": "passed",
            "n_prompts": direct_lens.n_prompts,
            "source_layers": direct_lens.source_layers,
            "target_layer": TARGET_LAYER,
            "statistics": direct_statistics,
            "matrix_sha256": {
                str(layer): tensor_sha256(matrix)
                for layer, matrix in direct_lens.jacobians.items()
            },
            "resources": direct_resource,
        }
        log.emit("phase_e3_direct_fit", result=phase_e3)

        per_prompt: list[dict[int, torch.Tensor]] = []
        per_prompt_records: list[dict[str, Any]] = []
        for entry, prompt in zip(corpus["prompts"], prompts, strict=True):
            matrices, resource, statistics = compute_prompt_jacobians(
                model,
                prompt,
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
            )
            per_prompt.append(matrices)
            record = {
                "prompt_id": entry["prompt_id"],
                "resources": resource,
                "layer_statistics": statistics,
            }
            per_prompt_records.append(record)
            log.emit("explicit_single_prompt_jacobian", result=record)
        explicit_lens = JacobianLens(
            {
                layer: ordered_fp32_mean(
                    [matrices[layer] for matrices in per_prompt], range(5)
                )
                for layer in SOURCE_LAYERS
            },
            n_prompts=5,
            d_model=model.d_model,
            provenance=provenance,
        )
        averaging_comparison = compare_lenses(
            explicit_lens, direct_lens, selected_dimensions=SELECTED_DIMENSIONS
        )
        validate_lens_equivalence(averaging_comparison)
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        per_prompt_path = checkpoint_dir / "qwen3_4b_five_prompt_per_prompt_fp32.pt"
        torch.save(
            {
                "per_prompt_jacobians": per_prompt,
                "prompt_ids": provenance["prompt_ids"],
                "provenance": provenance,
            },
            per_prompt_path,
        )
        phase_e4 = {
            "status": "passed",
            "comparison": averaging_comparison,
            "thresholds": {
                "relative_frobenius_limit": 1e-6,
                "flattened_cosine_minimum": 0.999999,
            },
            "per_prompt_records": per_prompt_records,
            "per_prompt_artifact": {
                "path": str(per_prompt_path),
                "size_bytes": per_prompt_path.stat().st_size,
            },
        }
        log.emit("phase_e4_explicit_averaging", result=phase_e4)

        resume_checkpoint = checkpoint_dir / "qwen3_4b_five_prompt_resume.pt"
        resume_sidecar = Path(f"{resume_checkpoint}.provenance.json")
        if resume_checkpoint.exists() or resume_sidecar.exists():
            raise SmokeFailure("resume checkpoint already exists; refusing overwrite")
        partial_lens, partial_resource = _measure_fit(
            model,
            lambda: fit_with_provenance(
                model,
                prompts[:2],
                provenance=provenance,
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
                checkpoint_path=resume_checkpoint,
                resume=False,
            ),
            label="checkpoint_first_two",
        )
        _validate_fit_lens(partial_lens, n_prompts=2)
        resumed_lens, resumed_resource = _measure_fit(
            model,
            lambda: fit_with_provenance(
                model,
                prompts,
                provenance=provenance,
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
                checkpoint_path=resume_checkpoint,
                resume=True,
            ),
            label="checkpoint_resume_remaining_three",
        )
        _validate_fit_lens(resumed_lens, n_prompts=5)
        resume_comparison = compare_lenses(
            resumed_lens, direct_lens, selected_dimensions=SELECTED_DIMENSIONS
        )
        validate_lens_equivalence(resume_comparison)
        checkpoint_rejections = _checkpoint_rejection_tests(
            model, prompts, resume_checkpoint, provenance
        )
        phase_e5 = {
            "status": "passed",
            "partial_n_prompts": partial_lens.n_prompts,
            "resumed_n_prompts": resumed_lens.n_prompts,
            "source_layers": resumed_lens.source_layers,
            "comparison": resume_comparison,
            "matrix_sha256": {
                "direct": phase_e3["matrix_sha256"],
                "resumed": {
                    str(layer): tensor_sha256(matrix)
                    for layer, matrix in resumed_lens.jacobians.items()
                },
            },
            "resources": {
                "first_two": partial_resource,
                "remaining_three": resumed_resource,
            },
            "checkpoint": {
                "path": str(resume_checkpoint),
                "size_bytes": resume_checkpoint.stat().st_size,
                "sidecar_path": str(resume_sidecar),
                "sidecar_size_bytes": resume_sidecar.stat().st_size,
            },
            "provenance_rejections": checkpoint_rejections,
        }
        log.emit("phase_e5_checkpoint_resume", result=phase_e5)

        shard_a, shard_a_resource = _measure_fit(
            model,
            lambda: fit_with_provenance(
                model,
                prompts[:2],
                provenance=shard_provenance(provenance, [0, 1]),
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
            ),
            label="shard_a_prompts_1_2",
        )
        shard_b, shard_b_resource = _measure_fit(
            model,
            lambda: fit_with_provenance(
                model,
                prompts[2:],
                provenance=shard_provenance(provenance, [2, 3, 4]),
                source_layers=SOURCE_LAYERS,
                target_layer=TARGET_LAYER,
                dim_batch=DIM_BATCH,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
            ),
            label="shard_b_prompts_3_5",
        )
        shard_a_path = checkpoint_dir / "qwen3_4b_five_prompt_shard_a_fp32.pt"
        shard_b_path = checkpoint_dir / "qwen3_4b_five_prompt_shard_b_fp32.pt"
        shard_a.save(str(shard_a_path), dtype=torch.float32)
        shard_b.save(str(shard_b_path), dtype=torch.float32)
        merged_lens = merge_experiment_lenses(
            [shard_a, shard_b], expected_provenance=provenance
        )
        _validate_fit_lens(merged_lens, n_prompts=5)
        merge_comparison = compare_lenses(
            merged_lens, direct_lens, selected_dimensions=SELECTED_DIMENSIONS
        )
        validate_lens_equivalence(merge_comparison)
        merge_rejections = _merge_rejection_tests(shard_a, shard_b, provenance)
        phase_e6 = {
            "status": "passed",
            "weighted_prompt_count": merged_lens.n_prompts,
            "comparison": merge_comparison,
            "resources": {"shard_a": shard_a_resource, "shard_b": shard_b_resource},
            "artifacts": {
                "shard_a": {
                    "path": str(shard_a_path),
                    "size_bytes": shard_a_path.stat().st_size,
                },
                "shard_b": {
                    "path": str(shard_b_path),
                    "size_bytes": shard_b_path.stat().st_size,
                },
            },
            "provenance_rejections": merge_rejections,
        }
        log.emit("phase_e6_shard_merge", result=phase_e6)

        reverse_lens = JacobianLens(
            {
                layer: ordered_fp32_mean(
                    [matrices[layer] for matrices in per_prompt], reversed(range(5))
                )
                for layer in SOURCE_LAYERS
            },
            n_prompts=5,
            d_model=model.d_model,
            provenance=provenance,
        )
        order_comparison = compare_lenses(
            reverse_lens, explicit_lens, selected_dimensions=SELECTED_DIMENSIONS
        )
        if not all(value["all_finite"] for value in order_comparison.values()):
            raise SmokeFailure("prompt-order comparison contains NaN/Inf")
        phase_e8 = {
            "status": "passed",
            "forward_order": provenance["prompt_ids"],
            "reverse_order": list(reversed(provenance["prompt_ids"])),
            "comparison": order_comparison,
        }
        log.emit("phase_e8_prompt_order", result=phase_e8)

        lens_dir = output_dir / "lenses"
        lens_dir.mkdir(parents=True, exist_ok=True)
        lens_path = lens_dir / "qwen3_4b_five_prompt_l12_l24_l34_to_l35_fp16.pt"
        fp32_reference_path = (
            checkpoint_dir / "qwen3_4b_five_prompt_direct_fit_fp32.pt"
        )
        direct_lens.save(str(lens_path), dtype=torch.float16)
        torch.save(
            {
                "jacobians": direct_lens.jacobians,
                "n_prompts": direct_lens.n_prompts,
                "provenance": provenance,
            },
            fp32_reference_path,
        )

        resources = {
            "phase_e0": e0_resources,
            "phase_e1": phase_e1,
            "phase_e2": e2_resource,
            "phase_e3": direct_resource,
            "phase_e4": [record["resources"] for record in per_prompt_records],
            "phase_e5": phase_e5["resources"],
            "phase_e6": phase_e6["resources"],
        }
        all_resource_records: list[dict[str, Any]] = [
            e2_resource,
            direct_resource,
            partial_resource,
            resumed_resource,
            shard_a_resource,
            shard_b_resource,
            *e0_resources.values(),
            *[record["resources"] for record in per_prompt_records],
        ]
        summary = {
            "schema_version": 1,
            "status": "pending_independent_load_validation",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "command": [sys.executable, *sys.argv],
            "git": git_state,
            "resolved_configuration": resolved,
            "model_metadata": model_metadata,
            "model_fingerprints": fingerprints,
            "config_commit_hash": getattr(config, "_commit_hash", None),
            "provenance": provenance,
            "frozen_corpus": corpus,
            "phase_e0_batch_attribution": phase_e0,
            "phase_e1_frozen_corpus": phase_e1,
            "phase_e2_l12_preflight": phase_e2,
            "phase_e3_direct_fit": phase_e3,
            "phase_e4_explicit_averaging": phase_e4,
            "phase_e5_checkpoint_resume": phase_e5,
            "phase_e6_shard_merge": phase_e6,
            "phase_e8_prompt_order": phase_e8,
            "resources": resources,
            "overall_observed_resources": {
                "wall_clock_seconds_before_independent_load": time.perf_counter()
                - total_started,
                "max_cuda_allocated_bytes": max(
                    record["cuda_peak_allocated_bytes"]
                    for record in all_resource_records
                ),
                "max_cuda_reserved_bytes": max(
                    record["cuda_peak_reserved_bytes"]
                    for record in all_resource_records
                ),
                "max_process_rss_bytes": max(
                    record.get(
                        "process_peak_rss_bytes", record.get("process_rss_bytes", 0)
                    )
                    for record in all_resource_records
                ),
            },
            "artifacts": {
                "fp16_lens": {
                    "path": str(lens_path),
                    "size_bytes": lens_path.stat().st_size,
                },
                "fp32_direct_reference": {
                    "path": str(fp32_reference_path),
                    "size_bytes": fp32_reference_path.stat().st_size,
                },
                "per_prompt_fp32": phase_e4["per_prompt_artifact"],
                "resume_checkpoint": phase_e5["checkpoint"],
                "shards": phase_e6["artifacts"],
                "manifest": {"path": str(manifest_path)},
                "log": {"path": str(log_path)},
            },
        }
        _write_manifest(manifest_path, summary)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.validate_multiprompt_load",
                "--lens-path",
                str(lens_path),
                "--fp32-reference-path",
                str(fp32_reference_path),
                "--manifest-path",
                str(manifest_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        if not lines:
            raise SmokeFailure("independent load validator produced no output")
        load_result = json.loads(lines[-1])
        _validate_fp16(load_result)
        summary["phase_e7_save_load"] = {
            "status": "passed",
            "result": load_result,
            "wall_clock_seconds": time.perf_counter() - total_started,
        }
        summary["status"] = "passed"
        summary["overall_observed_resources"]["total_wall_clock_seconds"] = (
            time.perf_counter() - total_started
        )
        _write_manifest(manifest_path, summary)
        log.emit("phase_e7_independent_save_load", result=load_result)
        log.emit(
            "run_complete",
            status="passed",
            total_wall_clock_seconds=time.perf_counter() - total_started,
        )
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
