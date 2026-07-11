"""Compute and validate one fixed-prompt Qwen3-4B full Jacobian.

The runner supports the validated adjacent L34 -> L35 baseline and the single
long-path L24 -> L35 validation. It calls jlens.jacobian_for_prompt directly
and never fits a multi-prompt or multi-layer lens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch
import transformers

import jlens
from experiments.single_jacobian_utils import (
    ESTIMATOR_VERSION,
    SELECTED_DIMENSIONS,
    ProgressCapture,
    causal_position_spot_check,
    compare_full_matrices,
    compare_selected_rows,
    direct_estimator_rows,
    matrix_statistics,
    position_policy,
    validate_matrix_assembly,
    validate_selected_rows,
)
from experiments.smoke_qwen4b import (
    DEFAULT_GRADIENT_PROMPT,
    MODEL_PATH_ENV,
    SmokeFailure,
    _git_state,
    _load_tokenizer,
    _model_fingerprints,
    _resolve_model_path,
    _token_rows,
    _validate_model_placement,
    _validate_runtime,
    _write_manifest,
)

DEFAULT_OUTPUT_DIR = Path("artifacts")
DEFAULT_MANIFEST = Path("artifacts/manifests/qwen3_4b_single_jacobian.json")
DEFAULT_BASELINE_MANIFEST = DEFAULT_MANIFEST
LONG_PATH_MANIFEST = Path("artifacts/manifests/qwen3_4b_long_path_jacobian.json")
CUDA_RESERVED_LIMIT_BYTES = 14 * 1024**3


class RunLog:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def emit(self, event: str, **payload: Any) -> None:
        line = json.dumps({"event": event, **payload}, ensure_ascii=False)
        self.lines.append(line)
        print(line, flush=True)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--prompt", default=DEFAULT_GRADIENT_PROMPT)
    parser.add_argument("--source-layer", type=int, default=34)
    parser.add_argument("--target-layer", type=int, default=35)
    parser.add_argument(
        "--dim-batch",
        type=int,
        action="append",
        help="repeat for each assembly to run; defaults to 1 and 4",
    )
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--skip-first", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument(
        "--baseline-manifest",
        type=Path,
        default=DEFAULT_BASELINE_MANIFEST,
        help="validated L34->L35 manifest used to lock long-path inputs",
    )
    return parser.parse_args(argv)


def _load_model(model_path: Path) -> tuple[Any, jlens.HFLensModel, dict[str, Any]]:
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    _validate_runtime(device, dtype)
    config = transformers.AutoConfig.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
    ).to(device)
    hf_model.eval()
    _validate_model_placement(hf_model, device)
    tokenizer = _load_tokenizer(model_path, force_bos=False)
    model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)
    parameter_devices = sorted({str(parameter.device) for parameter in hf_model.parameters()})
    metadata = {
        "config_model_type": config.model_type,
        "text_config": config.get_text_config().to_dict(),
        "layout": model.layout.__dict__,
        "n_layers": model.n_layers,
        "hidden_size": model.d_model,
        "vocabulary_size": config.get_text_config().vocab_size,
        "parameter_devices": parameter_devices,
        "parameter_dtypes": sorted({str(p.dtype) for p in hf_model.parameters()}),
        "hf_device_map": getattr(hf_model, "hf_device_map", None),
    }
    return config, model, metadata


def compute_full_matrix(
    model: jlens.LensModel,
    prompt: str,
    *,
    source_layer: int,
    target_layer: int,
    dim_batch: int,
    max_seq_len: int,
    skip_first: int,
    log: RunLog,
) -> tuple[torch.Tensor, dict[str, Any]]:
    logger = logging.getLogger("jlens.fitting")
    old_level = logger.level
    progress = ProgressCapture(
        dim_batch=dim_batch,
        d_model=model.d_model,
        max_reserved_bytes=CUDA_RESERVED_LIMIT_BYTES,
    )
    logger.addHandler(progress)
    logger.setLevel(logging.DEBUG)
    torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    started = time.perf_counter()
    captured_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("always")
            jacobians, seq_len, n_valid = jlens.jacobian_for_prompt(
                model,
                prompt,
                source_layers=[source_layer],
                target_layer=target_layer,
                dim_batch=dim_batch,
                max_seq_len=max_seq_len,
                skip_first=skip_first,
            )
            captured_warnings = [str(record.message) for record in warning_records]
    finally:
        logger.removeHandler(progress)
        logger.setLevel(old_level)
    backward_calls = math.ceil(model.d_model / dim_batch)
    progress.finish(backward_calls)
    matrix = jacobians[source_layer]
    resource = {
        "dim_batch": dim_batch,
        "wall_clock_seconds": time.perf_counter() - started,
        "backward_calls": backward_calls,
        "completed_output_dimensions": model.d_model,
        "prompt_token_count": seq_len,
        "valid_position_count": n_valid,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "cpu_peak_rss_bytes": max(progress.peak_rss_bytes, process.memory_info().rss),
        "jacobian_cpu_memory_bytes": matrix.nelement() * matrix.element_size(),
        "warnings": captured_warnings,
        "cuda_oom": False,
        "cpu_gpu_offload": False,
        "progress": progress.events,
    }
    log.emit("full_jacobian_complete", resources=resource)
    return matrix, resource


def _validate_matrix(matrix: torch.Tensor, d_model: int) -> None:
    if matrix.shape != (d_model, d_model):
        raise SmokeFailure(
            f"Jacobian shape {tuple(matrix.shape)} != {(d_model, d_model)}"
        )
    if matrix.dtype != torch.float32 or matrix.device.type != "cpu":
        raise SmokeFailure(
            f"Jacobian must be CPU float32, got {matrix.device} {matrix.dtype}"
        )
    if not torch.isfinite(matrix).all():
        raise SmokeFailure("Jacobian contains NaN or Inf")
    if torch.count_nonzero(matrix) == 0:
        raise SmokeFailure("Jacobian is all zero")


def _config_file_hash(fingerprints: dict[str, Any]) -> str:
    for entry in fingerprints["model"]["files"]:
        if entry["path"] == "config.json":
            return entry["sha256"]
    raise SmokeFailure("model fingerprint does not contain config.json")


def _build_provenance(
    *,
    model_path: Path,
    fingerprints: dict[str, Any],
    prompt: str,
    token_ids: list[int],
    policy: dict[str, Any],
    source_layer: int,
    target_layer: int,
    max_seq_len: int,
    dim_batch: int,
    hidden_size: int,
    git_commit: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "model_id_or_path": str(model_path),
        "model_files_sha256": fingerprints["model"]["sha256"],
        "model_config_sha256": _config_file_hash(fingerprints),
        "tokenizer_sha256": fingerprints["tokenizer"]["sha256"],
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "token_ids": token_ids,
        "hidden_size": hidden_size,
        "source_layer": source_layer,
        "target_layer": target_layer,
        "position_policy": policy,
        "max_seq_len": max_seq_len,
        "dim_batch": dim_batch,
        "model_dtype": "torch.bfloat16",
        "jacobian_accumulation_dtype": "torch.float32",
        "estimator_version": ESTIMATOR_VERSION,
        "git_commit": git_commit,
    }


def _validate_fp16_result(result: dict[str, Any]) -> None:
    if result["shape"] != [2560, 2560]:
        raise SmokeFailure(f"loaded FP16 lens has wrong shape: {result['shape']}")
    if not result["metadata_preserved"]:
        raise SmokeFailure("FP16 lens provenance was not preserved")
    if not result["wrong_model_provenance_rejected"]:
        raise SmokeFailure("wrong same-width model provenance was not rejected")
    for key in (
        "wrong_source_layer_rejected",
        "wrong_target_layer_rejected",
        "wrong_prompt_hash_rejected",
        "missing_expected_provenance_rejected",
    ):
        if not result[key]:
            raise SmokeFailure(f"independent load validation failed: {key}")
    matrix = result["matrix_round_trip"]
    if (
        not matrix["all_finite"]
        or matrix["relative_frobenius_error"] > 0.001
        or matrix["flattened_cosine_similarity"] < 0.999999
    ):
        raise SmokeFailure(
            "FP16 matrix round trip failed: relative Frobenius="
            f"{matrix['relative_frobenius_error']:.3e}, cosine="
            f"{matrix['flattened_cosine_similarity']:.8f}"
        )
    for index, metrics in result["fixed_residual_vector_metrics"].items():
        if (
            not metrics["all_finite"]
            or metrics["relative_l2_error"] > 0.001
            or metrics["cosine_similarity"] < 0.999999
        ):
            raise SmokeFailure(f"FP16 residual-vector check failed for vector {index}")


def _load_and_validate_baseline(
    path: Path,
    *,
    prompt: str,
    token_ids: list[int],
    policy: dict[str, Any],
    fingerprints: dict[str, Any],
) -> dict[str, Any]:
    path = path.expanduser().resolve()
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if baseline.get("status") != "passed":
        raise SmokeFailure(f"baseline manifest is not passed: {path}")
    resolved = baseline.get("resolved_configuration", {})
    if (resolved.get("source_layer"), resolved.get("target_layer")) != (34, 35):
        raise SmokeFailure("baseline manifest is not the L34->L35 validation")
    if resolved.get("prompt") != prompt:
        raise SmokeFailure("prompt differs from the adjacent-layer baseline")
    if baseline.get("token_ids") != token_ids:
        raise SmokeFailure("token IDs differ from the adjacent-layer baseline")
    if baseline.get("position_policy") != policy:
        raise SmokeFailure("effective position policy differs from baseline")
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    provenance = baseline.get("provenance", {})
    if provenance.get("prompt_sha256") != prompt_hash:
        raise SmokeFailure("prompt hash differs from the adjacent-layer baseline")
    if provenance.get("model_files_sha256") != fingerprints["model"]["sha256"]:
        raise SmokeFailure("model files differ from the adjacent-layer baseline")
    if provenance.get("tokenizer_sha256") != fingerprints["tokenizer"]["sha256"]:
        raise SmokeFailure("tokenizer differs from the adjacent-layer baseline")
    return baseline


def _descriptive_baseline_comparison(
    long_statistics: dict[str, Any],
    long_resources: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    adjacent_statistics = baseline["matrix_statistics"]["4"]
    adjacent_resources = baseline["resources"]["4"]
    statistic_keys = (
        "frobenius_norm",
        "spectral_norm_power_iteration",
        "diagonal_frobenius_energy_ratio",
        "diagonal",
        "row_l2_norm",
        "column_l2_norm",
        "exact_zero_fraction",
    )
    return {
        "comparison_kind": "descriptive_only_no_elementwise_or_semantic_claim",
        "long_path_l24_to_l35": {
            **{key: long_statistics[key] for key in statistic_keys},
            "wall_clock_seconds": long_resources["wall_clock_seconds"],
            "cuda_peak_allocated_bytes": long_resources[
                "cuda_peak_allocated_bytes"
            ],
            "cuda_peak_reserved_bytes": long_resources["cuda_peak_reserved_bytes"],
        },
        "adjacent_l34_to_l35": {
            **{key: adjacent_statistics[key] for key in statistic_keys},
            "wall_clock_seconds": adjacent_resources["wall_clock_seconds"],
            "cuda_peak_allocated_bytes": adjacent_resources[
                "cuda_peak_allocated_bytes"
            ],
            "cuda_peak_reserved_bytes": adjacent_resources[
                "cuda_peak_reserved_bytes"
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    model_path = _resolve_model_path(args.model_path)
    dim_batches = args.dim_batch or [1, 4]
    layer_pair = (args.source_layer, args.target_layer)
    if layer_pair == (34, 35) and dim_batches == [1, 4]:
        validation_mode = "adjacent_baseline"
        primary_dim_batch = 1
        default_manifest = DEFAULT_MANIFEST
        artifact_stem = "qwen3_4b_prompt01_l34_to_l35"
        log_filename = "qwen3_4b_single_jacobian.txt"
    elif layer_pair == (24, 35) and dim_batches == [4]:
        validation_mode = "long_path"
        primary_dim_batch = 4
        default_manifest = LONG_PATH_MANIFEST
        artifact_stem = "qwen3_4b_prompt01_l24_to_l35"
        log_filename = "qwen3_4b_long_path_jacobian.txt"
    else:
        raise SmokeFailure(
            "supported configurations are L34->L35 with dim batches [1, 4] "
            f"or L24->L35 with [4]; got {layer_pair} with {dim_batches}"
        )
    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = (args.manifest_path or default_manifest).expanduser().resolve()
    baseline_manifest_path = args.baseline_manifest.expanduser().resolve()
    log_path = output_dir / "logs" / log_filename
    log = RunLog()
    resolved = {
        "validation_mode": validation_mode,
        "model_path": str(model_path),
        "prompt": args.prompt,
        "dtype": "torch.bfloat16",
        "device": "cuda:0",
        "compile": False,
        "device_map": None,
        "local_files_only": True,
        "force_bos": False,
        "source_layer": args.source_layer,
        "target_layer": args.target_layer,
        "dim_batches": dim_batches,
        "max_seq_len": args.max_seq_len,
        "skip_first": args.skip_first,
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "baseline_manifest_path": (
            str(baseline_manifest_path) if validation_mode == "long_path" else None
        ),
        "estimator_version": ESTIMATOR_VERSION,
    }
    log.emit("resolved_configuration", **resolved)
    try:
        fingerprints = _model_fingerprints(model_path)
        config, model, model_metadata = _load_model(model_path)
        if model.n_layers != 36 or model.d_model != 2560:
            raise SmokeFailure(
                f"expected Qwen3-4B 36x2560, got {model.n_layers}x{model.d_model}"
            )
        raw_ids = model.tokenizer(args.prompt, return_tensors="pt").input_ids.to(
            model.input_device
        )
        input_ids = model.encode(args.prompt, max_length=args.max_seq_len)
        if not torch.equal(raw_ids, input_ids):
            raise SmokeFailure("prompt was truncated or tokenization changed")
        token_rows = _token_rows(model.tokenizer, input_ids)
        policy = position_policy(input_ids.shape[1], args.skip_first)
        log.emit("tokens_and_position_policy", token_rows=token_rows, policy=policy)
        git_state = _git_state()
        baseline: dict[str, Any] | None = None
        if validation_mode == "long_path":
            baseline = _load_and_validate_baseline(
                baseline_manifest_path,
                prompt=args.prompt,
                token_ids=input_ids[0].tolist(),
                policy=policy,
                fingerprints=fingerprints,
            )
            log.emit(
                "baseline_lock_validated",
                baseline_manifest=str(baseline_manifest_path),
                token_ids_match=True,
                prompt_hash_match=True,
                position_policy_match=True,
                model_fingerprint_match=True,
                tokenizer_fingerprint_match=True,
            )

        matrices: dict[int, torch.Tensor] = {}
        resources: dict[int, dict[str, Any]] = {}
        statistics: dict[int, dict[str, Any]] = {}
        selected_validation: dict[int, dict[str, Any]] = {}
        for dim_batch in dim_batches:
            matrix, resource = compute_full_matrix(
                model,
                args.prompt,
                source_layer=args.source_layer,
                target_layer=args.target_layer,
                dim_batch=dim_batch,
                max_seq_len=args.max_seq_len,
                skip_first=args.skip_first,
                log=log,
            )
            _validate_matrix(matrix, model.d_model)
            matrices[dim_batch] = matrix
            resources[dim_batch] = resource
            statistics[dim_batch] = matrix_statistics(matrix)
            log.emit(
                "matrix_statistics", dim_batch=dim_batch, statistics=statistics[dim_batch]
            )

            torch.cuda.reset_peak_memory_stats()
            reference_started = time.perf_counter()
            reference_rows = direct_estimator_rows(
                model,
                input_ids,
                source_layer=args.source_layer,
                target_layer=args.target_layer,
                source_positions=policy["source_positions"],
                target_positions=policy["target_positions"],
                output_dimensions=SELECTED_DIMENSIONS,
            )
            reference_resources = {
                "wall_clock_seconds": time.perf_counter() - reference_started,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "process_rss_bytes": psutil.Process().memory_info().rss,
                "batch_replication": 1,
            }
            comparisons = compare_selected_rows(matrix, reference_rows)
            validate_selected_rows(comparisons)
            selected_validation[dim_batch] = comparisons
            log.emit(
                "selected_row_validation",
                dim_batch=dim_batch,
                output_dimensions=SELECTED_DIMENSIONS,
                comparisons=comparisons,
                thresholds={"relative_l2_limit": 0.02, "cosine_minimum": 0.999},
                resources=reference_resources,
            )
            if resource["cuda_peak_reserved_bytes"] > CUDA_RESERVED_LIMIT_BYTES:
                raise SmokeFailure(
                    "CUDA reserved memory exceeded 14 GiB hard gate"
                )

        assembly_comparison: dict[str, Any] | None = None
        causal_check: dict[str, Any] | None = None
        causal_resources: dict[str, Any] | None = None
        baseline_comparison: dict[str, Any] | None = None
        if validation_mode == "adjacent_baseline":
            assembly_comparison = compare_full_matrices(
                matrices[1],
                matrices[4],
                sample_rows=32,
                seed=0,
                selected_dimensions=SELECTED_DIMENSIONS,
            )
            validate_matrix_assembly(assembly_comparison)
            log.emit(
                "dim_batch_assembly_validation",
                reference_dim_batch=1,
                candidate_dim_batch=4,
                comparison=assembly_comparison,
                thresholds={
                    "relative_frobenius_limit": 0.02,
                    "flattened_cosine_minimum": 0.999,
                },
            )
        else:
            torch.cuda.reset_peak_memory_stats()
            causal_started = time.perf_counter()
            causal_check = causal_position_spot_check(
                model,
                input_ids,
                source_layer=args.source_layer,
                target_layer=args.target_layer,
                target_positions=[15, 22, 30],
            )
            causal_resources = {
                "wall_clock_seconds": time.perf_counter() - causal_started,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "process_rss_bytes": psutil.Process().memory_info().rss,
                "batch_replication": 1,
            }
            log.emit(
                "causal_position_spot_check",
                result=causal_check,
                resources=causal_resources,
            )
            assert baseline is not None
            baseline_comparison = _descriptive_baseline_comparison(
                statistics[4], resources[4], baseline
            )
            log.emit(
                "adjacent_layer_baseline_descriptive_comparison",
                comparison=baseline_comparison,
            )

        provenance = _build_provenance(
            model_path=model_path,
            fingerprints=fingerprints,
            prompt=args.prompt,
            token_ids=input_ids[0].tolist(),
            policy=policy,
            source_layer=args.source_layer,
            target_layer=args.target_layer,
            max_seq_len=args.max_seq_len,
            dim_batch=primary_dim_batch,
            hidden_size=model.d_model,
            git_commit=git_state["commit"],
        )
        jacobian_dir = output_dir / "jacobians"
        lens_dir = output_dir / "lenses"
        jacobian_dir.mkdir(parents=True, exist_ok=True)
        lens_dir.mkdir(parents=True, exist_ok=True)
        fp32_paths = {
            dim_batch: jacobian_dir / f"{artifact_stem}_db{dim_batch}_fp32.pt"
            for dim_batch in dim_batches
        }
        for dim_batch, path in fp32_paths.items():
            artifact_provenance = {**provenance, "dim_batch": dim_batch}
            torch.save(
                {
                    "jacobian": matrices[dim_batch],
                    "provenance": artifact_provenance,
                },
                path,
            )
            resources[dim_batch]["output_file_size_bytes"] = path.stat().st_size
        lens_path = lens_dir / f"{artifact_stem}_fp16.pt"
        lens = jlens.JacobianLens(
            {args.source_layer: matrices[primary_dim_batch]},
            n_prompts=1,
            d_model=model.d_model,
            provenance=provenance,
        )
        lens.save(str(lens_path), dtype=torch.float16)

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
            "token_ids": input_ids[0].tolist(),
            "token_rows": token_rows,
            "position_policy": policy,
            "matrix_statistics": {str(k): v for k, v in statistics.items()},
            "resources": {str(k): v for k, v in resources.items()},
            "selected_row_validation": {
                str(k): v for k, v in selected_validation.items()
            },
            "provenance": provenance,
            "artifacts": {
                **{
                    f"fp32_dim_batch_{dim_batch}": {
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                    }
                    for dim_batch, path in fp32_paths.items()
                },
                "fp16_lens": {
                    "path": str(lens_path),
                    "size_bytes": lens_path.stat().st_size,
                },
                "manifest": {"path": str(manifest_path)},
                "log": {"path": str(log_path)},
            },
        }
        if assembly_comparison is not None:
            summary["dim_batch_assembly_validation"] = assembly_comparison
        if causal_check is not None:
            summary["causal_position_spot_check"] = causal_check
            summary["causal_position_resources"] = causal_resources
        if baseline_comparison is not None:
            summary["adjacent_layer_baseline_comparison"] = baseline_comparison
        _write_manifest(manifest_path, summary)

        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.validate_single_jacobian_load",
                "--lens-path",
                str(lens_path),
                "--fp32-path",
                str(fp32_paths[primary_dim_batch]),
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
        load_validation = json.loads(lines[-1])
        _validate_fp16_result(load_validation)
        log.emit("independent_load_validation", result=load_validation)
        summary["status"] = "passed"
        summary["independent_load_validation"] = load_validation
        _write_manifest(manifest_path, summary)
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
