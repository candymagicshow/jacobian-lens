"""Fit one frozen 25-prompt semantic Jacobian shard on local Qwen3-4B."""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch

import jlens
from experiments.compute_single_jacobian import RunLog, _load_model
from experiments.multiprompt_utils import (
    CUDA_RESERVED_LIMIT_BYTES,
    compact_matrix_statistics,
    fit_with_provenance,
    tensor_sha256,
)
from experiments.semantic_fit_utils import (
    SOURCE_LAYERS,
    TARGET_LAYER,
    build_semantic_common_provenance,
    semantic_shard_provenance,
    validate_semantic_corpus,
)
from experiments.single_jacobian_utils import ProgressCapture
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    SmokeFailure,
    _git_state,
    _model_fingerprints,
    _resolve_model_path,
    _write_manifest,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=Path("data/baseline/wikitext_100_equal_length_prompts.json"),
    )
    parser.add_argument(
        "--evaluation-manifest",
        type=Path,
        default=Path("data/evaluations/qwen3_4b_semantic_sanity.json"),
    )
    parser.add_argument("--shard-id", type=int, choices=range(4), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _validate_lens(lens: jlens.JacobianLens) -> None:
    if lens.n_prompts != 25 or lens.source_layers != SOURCE_LAYERS:
        raise SmokeFailure("semantic shard has wrong prompt count or layers")
    if lens.d_model != 2560:
        raise SmokeFailure("semantic shard has wrong hidden size")
    for layer, matrix in lens.jacobians.items():
        if (
            matrix.shape != (2560, 2560)
            or matrix.dtype != torch.float32
            or matrix.device.type != "cpu"
            or not torch.isfinite(matrix).all()
            or torch.count_nonzero(matrix) == 0
        ):
            raise SmokeFailure(f"semantic shard L{layer} matrix failed validation")


def main() -> int:
    args = _parse_args()
    started = time.perf_counter()
    shard_label = f"{args.shard_id:02d}"
    model_path = _resolve_model_path(args.model_path)
    corpus_path = args.corpus_path.expanduser().resolve()
    evaluation_path = args.evaluation_manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint_path = (
        output_dir / "checkpoints" / f"qwen3_4b_semantic_shard_{shard_label}_fp32.pt"
    )
    lens_path = (
        output_dir / "lenses" / f"qwen3_4b_semantic_shard_{shard_label}_fp16.pt"
    )
    manifest_path = (
        output_dir / "manifests" / f"qwen3_4b_semantic_shard_{shard_label}.json"
    )
    log_path = output_dir / "logs" / f"qwen3_4b_semantic_shard_{shard_label}.txt"
    log = RunLog()
    resolved = {
        "model_path": str(model_path),
        "corpus_path": str(corpus_path),
        "evaluation_manifest": str(evaluation_path),
        "shard_id": args.shard_id,
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "dim_batch": 4,
        "max_seq_len": 64,
        "skip_first": 16,
        "dtype": "torch.bfloat16",
        "device": "cuda:0",
        "compile": False,
        "device_map": None,
        "local_files_only": True,
        "force_bos": False,
        "checkpoint_every": 5,
        "resume": args.resume,
    }
    log.emit("resolved_configuration", **resolved)
    try:
        if not args.resume and (
            checkpoint_path.exists()
            or Path(f"{checkpoint_path}.provenance.json").exists()
            or lens_path.exists()
            or manifest_path.exists()
        ):
            raise SmokeFailure(
                "semantic shard artifacts already exist; pass --resume explicitly"
            )
        fingerprints = _model_fingerprints(model_path)
        _, model, model_metadata = _load_model(model_path)
        if model.n_layers != 36 or model.d_model != 2560:
            raise SmokeFailure("model is not the validated Qwen3-4B layout")
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        corpus = validate_semantic_corpus(
            corpus_path,
            model.tokenizer,
            tokenizer_sha256=fingerprints["tokenizer"]["sha256"],
            evaluation_protocol_sha256=evaluation["protocol_sha256"],
        )
        git_state = _git_state()
        common = build_semantic_common_provenance(
            model_path=model_path,
            fingerprints=fingerprints,
            corpus_path=corpus_path,
            corpus=corpus,
            git_commit=git_state["commit"],
        )
        provenance = semantic_shard_provenance(common, corpus, args.shard_id)
        entries = [
            entry for entry in corpus["prompts"] if entry["shard_id"] == args.shard_id
        ]
        if [entry["prompt_id"] for entry in entries] != provenance["shard_prompt_ids"]:
            raise SmokeFailure("runtime semantic shard membership mismatch")
        prompts = [entry["raw_text"] for entry in entries]

        logger = logging.getLogger("jlens.fitting")
        old_level = logger.level
        progress = ProgressCapture(
            dim_batch=4,
            d_model=model.d_model,
            max_reserved_bytes=CUDA_RESERVED_LIMIT_BYTES,
        )
        logger.addHandler(progress)
        logger.setLevel(logging.DEBUG)
        torch.cuda.reset_peak_memory_stats()
        captured_warnings: list[str] = []
        fit_started = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always")
                lens = fit_with_provenance(
                    model,
                    prompts,
                    provenance=provenance,
                    source_layers=SOURCE_LAYERS,
                    target_layer=TARGET_LAYER,
                    dim_batch=4,
                    max_seq_len=64,
                    skip_first=16,
                    checkpoint_path=checkpoint_path,
                    resume=args.resume,
                    checkpoint_every=5,
                    skip_invalid_prompts=False,
                )
                captured_warnings = [str(record.message) for record in records]
        finally:
            logger.removeHandler(progress)
            logger.setLevel(old_level)
        _validate_lens(lens)
        prompts_computed = sum(
            event["completed_output_dimensions"] == model.d_model
            for event in progress.events
        )
        resources = {
            "wall_clock_seconds": time.perf_counter() - fit_started,
            "prompts_computed_this_process": prompts_computed,
            "backward_calls": prompts_computed * (model.d_model // 4),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "process_peak_rss_bytes": max(
                progress.peak_rss_bytes, psutil.Process().memory_info().rss
            ),
            "warnings": captured_warnings,
            "cpu_gpu_offload": False,
            "progress": progress.events,
        }
        if resources["cuda_peak_reserved_bytes"] > CUDA_RESERVED_LIMIT_BYTES:
            raise SmokeFailure("semantic shard exceeded 14 GiB")
        lens_path.parent.mkdir(parents=True, exist_ok=True)
        lens.save(str(lens_path), dtype=torch.float16)
        summary: dict[str, Any] = {
            "schema_version": 1,
            "status": "passed",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "git": git_state,
            "resolved_configuration": resolved,
            "model_metadata": model_metadata,
            "model_fingerprints": fingerprints,
            "corpus_definition_sha256": corpus["corpus_definition_sha256"],
            "dataset": corpus["dataset"],
            "evaluation_protocol_sha256": evaluation["protocol_sha256"],
            "provenance": provenance,
            "prompt_ids": provenance["shard_prompt_ids"],
            "token_ids_match": True,
            "n_prompts": lens.n_prompts,
            "matrix_statistics": {
                str(layer): compact_matrix_statistics(matrix)
                for layer, matrix in lens.jacobians.items()
            },
            "matrix_sha256": {
                str(layer): tensor_sha256(matrix)
                for layer, matrix in lens.jacobians.items()
            },
            "resources": resources,
            "total_wall_clock_seconds": time.perf_counter() - started,
            "artifacts": {
                "fp16_lens": {
                    "path": str(lens_path),
                    "size_bytes": lens_path.stat().st_size,
                },
                "fp32_checkpoint": {
                    "path": str(checkpoint_path),
                    "size_bytes": checkpoint_path.stat().st_size,
                    "provenance_sidecar": f"{checkpoint_path}.provenance.json",
                },
                "manifest": str(manifest_path),
                "log": str(log_path),
            },
        }
        _write_manifest(manifest_path, summary)
        log.emit(
            "semantic_shard_complete",
            shard_id=args.shard_id,
            n_prompts=lens.n_prompts,
            resources=resources,
        )
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
