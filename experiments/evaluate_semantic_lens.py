"""Evaluate frozen semantic readouts and negative controls for local Qwen3-4B."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch

from experiments.compute_single_jacobian import RunLog, _load_model
from experiments.semantic_eval_utils import (
    CONTROL_SEEDS,
    VARIANTS,
    activation_at_source_position,
    apply_controls,
    column_permutation,
    exact_fixed_token_sets,
    frobenius_matched_random,
    paired_bootstrap_report,
    row_permutation,
    score_logits,
    summarize_records,
    validate_frozen_evaluations,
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

CUDA_RESERVED_LIMIT_BYTES = 14 * 1024**3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--lens-path", type=Path, action="append", required=True)
    parser.add_argument(
        "--lens-manifest-path", type=Path, action="append", required=True
    )
    parser.add_argument("--lens-id", action="append", required=True)
    parser.add_argument(
        "--evaluation-manifest",
        type=Path,
        default=Path("data/evaluations/qwen3_4b_semantic_sanity.json"),
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def _decode_top_tokens(
    tokenizer: Any,
    token_ids: list[int],
    cache: dict[int, str],
) -> list[str]:
    for token_id in token_ids:
        if token_id not in cache:
            cache[token_id] = tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
    return [cache[token_id] for token_id in token_ids]


def _top_reference(score: dict[str, Any], tokenizer: Any, cache: dict[int, str]) -> dict[str, Any]:
    token_ids = score["top_k_token_ids"][:10]
    return {
        "token_ids": token_ids,
        "decoded_fragments": _decode_top_tokens(tokenizer, token_ids, cache),
        "logits": score["top_k_logits"][:10],
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summaries[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)


def evaluate_lens(
    *,
    model: Any,
    lens: Any,
    lens_id: str,
    evaluation: dict[str, Any],
    log: RunLog,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if lens.source_layers != [12, 24, 34] or lens.d_model != 2560:
        raise SmokeFailure(f"{lens_id}: unexpected lens shape/layers")
    eligible_items = [item for item in evaluation["items"] if item["primary_eligible"]]
    device = model.input_device
    controls: dict[int, dict[str, torch.Tensor]] = {}
    for layer in lens.source_layers:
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

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    decode_cache: dict[int, str] = {}
    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always")
        for item_index, item in enumerate(eligible_items):
            input_ids = model.encode(item["raw_prompt"], max_length=512)
            if input_ids[0].tolist() != item["token_ids"]:
                raise SmokeFailure(f"runtime token mismatch: {item['evaluation_id']}")
            position = item["source_position"]
            with (
                ActivationRecorder(model.layers, at=[12, 24, 34, 35]) as recorder,
                torch.no_grad(),
            ):
                model.forward(input_ids)
                activations = {
                    layer: activation_at_source_position(
                        recorder.activations[layer].detach(), position
                    ).float()
                    for layer in [12, 24, 34, 35]
                }
            for layer in lens.source_layers:
                layer_control = controls[layer]
                residuals = apply_controls(
                    activations[layer],
                    layer_control["jacobian"],
                    layer_control["random"],
                    row_indices=layer_control["row_indices"],
                    column_inverse_indices=layer_control["column_inverse"],
                )
                residuals["final_model"] = activations[35]
                ordered_residuals = torch.stack(
                    [residuals[variant] for variant in VARIANTS]
                )
                logits_batch = model.unembed(ordered_residuals).float()
                scored = {
                    variant: score_logits(
                        logits_batch[variant_index],
                        item["accepted_token_ids"],
                        distractor_token_ids=item["distractor_token_ids"],
                        top_k=50,
                    )
                    for variant_index, variant in enumerate(VARIANTS)
                }
                final_reference = _top_reference(
                    scored["final_model"], model.tokenizer, decode_cache
                )
                vanilla_reference = _top_reference(
                    scored["vanilla_logit_lens"], model.tokenizer, decode_cache
                )
                for variant in VARIANTS:
                    score = scored[variant]
                    top_ids = score["top_k_token_ids"]
                    records.append(
                        {
                            "lens_id": lens_id,
                            "lens_n_prompts": lens.n_prompts,
                            "evaluation_id": item["evaluation_id"],
                            "task_group": item["task_group"],
                            "source_layer": layer,
                            "variant": variant,
                            "source_position": position,
                            "source_token_id": item["source_token_id"],
                            "source_token_fragment": item["source_token_fragment"],
                            "target_concept": item["target_concept"],
                            "target_aliases": item["target_aliases"],
                            "accepted_token_ids": item["accepted_token_ids"],
                            **score,
                            "top_k_decoded_fragments": _decode_top_tokens(
                                model.tokenizer, top_ids, decode_cache
                            ),
                            "final_model_top_tokens": final_reference,
                            "vanilla_logit_lens_top_tokens": vanilla_reference,
                        }
                    )
            if (item_index + 1) % 100 == 0 or item_index + 1 == len(eligible_items):
                log.emit(
                    "evaluation_progress",
                    lens_id=lens_id,
                    completed_items=item_index + 1,
                    total_items=len(eligible_items),
                    wall_clock_seconds=time.perf_counter() - started,
                    cuda_allocated_bytes=torch.cuda.memory_allocated(),
                    cuda_reserved_bytes=torch.cuda.memory_reserved(),
                    process_rss_bytes=psutil.Process().memory_info().rss,
                )
                if torch.cuda.memory_reserved() > CUDA_RESERVED_LIMIT_BYTES:
                    raise SmokeFailure("semantic evaluator exceeded 14 GiB")
        captured_warnings = [str(record.message) for record in warning_records]
    resource = {
        "lens_id": lens_id,
        "eligible_items": len(eligible_items),
        "record_count": len(records),
        "wall_clock_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "warnings": captured_warnings,
        "cpu_gpu_offload": False,
    }
    if any(record["nan_count"] or record["inf_count"] for record in records):
        raise SmokeFailure(f"{lens_id}: evaluator produced NaN/Inf")
    return records, resource


def main() -> int:
    args = _parse_args()
    if not (
        len(args.lens_path)
        == len(args.lens_manifest_path)
        == len(args.lens_id)
    ):
        raise SmokeFailure("lens path, manifest, and ID counts differ")
    if len(set(args.lens_id)) != len(args.lens_id):
        raise SmokeFailure("lens IDs must be unique")
    started = time.perf_counter()
    model_path = _resolve_model_path(args.model_path)
    log = RunLog()
    try:
        fingerprints = _model_fingerprints(model_path)
        _, model, model_metadata = _load_model(model_path)
        evaluation = validate_frozen_evaluations(
            args.evaluation_manifest.expanduser().resolve(),
            model.tokenizer,
            tokenizer_sha256=fingerprints["tokenizer"]["sha256"],
        )
        log.emit(
            "evaluation_protocol_validated",
            protocol_sha256=evaluation["protocol_sha256"],
            coverage=evaluation["coverage"],
        )
        all_records: list[dict[str, Any]] = []
        lens_resources: list[dict[str, Any]] = []
        lens_specs: list[dict[str, Any]] = []
        for lens_path_arg, lens_manifest_arg, lens_id in zip(
            args.lens_path,
            args.lens_manifest_path,
            args.lens_id,
            strict=True,
        ):
            lens_path = lens_path_arg.expanduser().resolve()
            lens_manifest_path = lens_manifest_arg.expanduser().resolve()
            lens_manifest = json.loads(lens_manifest_path.read_text(encoding="utf-8"))
            if "provenance" in lens_manifest:
                expected = lens_manifest["provenance"]
            else:
                try:
                    expected = lens_manifest["lenses"][lens_id]["provenance"]
                except KeyError as exc:
                    raise SmokeFailure(
                        f"{lens_id}: provenance not found in lens manifest"
                    ) from exc
            if expected["model_files_sha256"] != fingerprints["model"]["sha256"]:
                raise SmokeFailure(f"{lens_id}: lens model fingerprint mismatch")
            lens = load_experiment_lens(
                lens_path, expected_provenance=expected
            )
            records, resource = evaluate_lens(
                model=model,
                lens=lens,
                lens_id=lens_id,
                evaluation=evaluation,
                log=log,
            )
            all_records.extend(records)
            lens_resources.append(resource)
            lens_specs.append(
                {
                    "lens_id": lens_id,
                    "lens_path": str(lens_path),
                    "lens_manifest_path": str(lens_manifest_path),
                    "lens_n_prompts": lens.n_prompts,
                    "lens_provenance": expected,
                }
            )
            del lens
            torch.cuda.empty_cache()

        summaries = summarize_records(all_records)
        bootstrap = paired_bootstrap_report(
            all_records,
            samples=args.bootstrap_samples,
            seed=CONTROL_SEEDS["paired_bootstrap"],
        )
        fixed_sets = exact_fixed_token_sets(all_records)
        _write_jsonl(args.output_jsonl.expanduser().resolve(), all_records)
        _write_summary_csv(args.summary_csv.expanduser().resolve(), summaries)
        manifest = {
            "schema_version": 1,
            "status": "passed",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "command": [sys.executable, *sys.argv],
            "git": _git_state(),
            "model_path": str(model_path),
            "model_metadata": model_metadata,
            "model_fingerprints": fingerprints,
            "evaluation_manifest": str(args.evaluation_manifest.expanduser().resolve()),
            "evaluation_protocol_sha256": evaluation["protocol_sha256"],
            "coverage": evaluation["coverage"],
            "control_seeds": CONTROL_SEEDS,
            "lens_specs": lens_specs,
            "summary": summaries,
            "paired_bootstrap": bootstrap,
            "fixed_top10_sets_across_all_items": fixed_sets,
            "record_count": len(all_records),
            "resources": lens_resources,
            "total_wall_clock_seconds": time.perf_counter() - started,
            "outputs": {
                "jsonl": str(args.output_jsonl.expanduser().resolve()),
                "summary_csv": str(args.summary_csv.expanduser().resolve()),
                "manifest": str(args.manifest_path.expanduser().resolve()),
                "log": str(args.log_path.expanduser().resolve()),
            },
        }
        _write_manifest(args.manifest_path.expanduser().resolve(), manifest)
        log.emit(
            "semantic_evaluation_complete",
            record_count=len(all_records),
            total_wall_clock_seconds=time.perf_counter() - started,
        )
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(args.log_path.expanduser().resolve())


if __name__ == "__main__":
    raise SystemExit(main())
