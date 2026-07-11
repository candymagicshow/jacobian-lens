"""Compute and validate one Qwen3-4B layer-to-layer full Jacobian.

The runner is intentionally restricted to a single fixed prompt and the
adjacent L34 -> L35 map. It calls jlens.jacobian_for_prompt directly and never
fits a multi-prompt or multi-layer lens.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
import warnings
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
)

DEFAULT_OUTPUT_DIR = Path("artifacts")
DEFAULT_MANIFEST = Path("artifacts/manifests/qwen3_4b_single_jacobian.json")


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
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST)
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
    progress = ProgressCapture(dim_batch=dim_batch, d_model=model.d_model)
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


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    model_path = _resolve_model_path(args.model_path)
    dim_batches = args.dim_batch or [1, 4]
    if dim_batches != [1, 4]:
        raise SmokeFailure(
            f"this validation requires exactly --dim-batch 1 --dim-batch 4; got {dim_batches}"
        )
    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = args.manifest_path.expanduser().resolve()
    log_path = output_dir / "logs" / "qwen3_4b_single_jacobian.txt"
    log = RunLog()
    resolved = {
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
        if (args.source_layer, args.target_layer) != (34, 35):
            raise SmokeFailure("this task is restricted to source L34 and target L35")
        raw_ids = model.tokenizer(args.prompt, return_tensors="pt").input_ids.to(
            model.input_device
        )
        input_ids = model.encode(args.prompt, max_length=args.max_seq_len)
        if not torch.equal(raw_ids, input_ids):
            raise SmokeFailure("prompt was truncated or tokenization changed")
        token_rows = _token_rows(model.tokenizer, input_ids)
        policy = position_policy(input_ids.shape[1], args.skip_first)
        log.emit("tokens_and_position_policy", token_rows=token_rows, policy=policy)

        matrices: dict[int, torch.Tensor] = {}
        resources: dict[int, dict[str, Any]] = {}
        statistics: dict[int, dict[str, Any]] = {}
        selected_validation: dict[int, dict[str, Any]] = {}
        reference_rows: dict[int, torch.Tensor] | None = None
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

            if reference_rows is None:
                reference_rows = direct_estimator_rows(
                    model,
                    input_ids,
                    source_layer=args.source_layer,
                    target_layer=args.target_layer,
                    source_positions=policy["source_positions"],
                    target_positions=policy["target_positions"],
                    output_dimensions=SELECTED_DIMENSIONS,
                )
            comparisons = compare_selected_rows(matrix, reference_rows)
            validate_selected_rows(comparisons)
            selected_validation[dim_batch] = comparisons
            log.emit(
                "selected_row_validation",
                dim_batch=dim_batch,
                output_dimensions=SELECTED_DIMENSIONS,
                comparisons=comparisons,
                thresholds={"relative_l2_limit": 0.02, "cosine_minimum": 0.999},
            )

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

        # Later commits add independent-row, assembly, and persistence gates.
        summary = {
            "status": "assembly_computed_pending_validation",
            "git": _git_state(),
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
            "dim_batch_assembly_validation": assembly_comparison,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 0
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
