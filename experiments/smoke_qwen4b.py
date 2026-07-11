"""Trusted local-HuggingFace smoke test for the Qwen 4B baseline.

This script deliberately stops before fitting a complete Jacobian.  It first
checks that the HuggingFace wrapper reproduces the outer model's logits.  Later
stages add small, selected-dimension activation-gradient checks only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F
import transformers

import jlens

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_GRADIENT_PROMPT = (
    "During the quiet afternoon, a researcher opened a notebook and carefully "
    "described the weather, the nearby railway station, several old buildings, "
    "and the sequence of small decisions that led the team to revise its plan "
    "before the evening meeting began."
)
PROMPT_CASES = (
    ("newline_punctuation", "First line, with punctuation!\nSecond line: ready?"),
    ("cjk", "语言模型可以理解中文，也可以読む日本語。"),
)
MODEL_PATH_ENV = "QWEN4B_MODEL_PATH"
DEFAULT_MANIFEST_PATH = Path("artifacts/manifests/qwen4b_smoke.json")
REPEAT_RELATIVE_L2_LIMIT = 1e-5
BATCH_RELATIVE_L2_LIMIT = 2e-2
BATCH_COSINE_MINIMUM = 0.999
CAUSAL_FORBIDDEN_RATIO_LIMIT = 1e-5


class SmokeFailure(RuntimeError):
    """A required smoke-test invariant failed."""


class TelemetryRecorder:
    """Collect wall-clock, process RSS, and CUDA peak memory for named steps."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._process = psutil.Process()

    @contextlib.contextmanager
    def measure(self, step: str, **metadata: Any):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rss_before = self._process.memory_info().rss
        started = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            rss_after = self._process.memory_info().rss
            record = {
                "step": step,
                "wall_clock_seconds": time.perf_counter() - started,
                "cuda_max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_max_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
                "cpu_rss_before_bytes": rss_before,
                "cpu_rss_after_bytes": rss_after,
                "cpu_rss_delta_bytes": rss_after - rss_before,
                **metadata,
            }
            self.records.append(record)
            print(json.dumps({"event": "telemetry", **record}, ensure_ascii=False))


def _jsonable_config(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return config.to_dict()
    raise SmokeFailure(f"config {type(config).__name__} has no to_dict()")


def _dtype_from_name(name: str) -> torch.dtype:
    normalized = name.lower().replace("torch.", "")
    choices = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    try:
        return choices[normalized]
    except KeyError as exc:
        raise SmokeFailure(
            f"unsupported dtype {name!r}; choose bfloat16/bf16 or float16/fp16"
        ) from exc


def _resolve_model_path(cli_value: str | None) -> Path:
    raw = cli_value or os.environ.get(MODEL_PATH_ENV)
    if not raw:
        raise SmokeFailure(
            f"model path is required: pass --model-path or set {MODEL_PATH_ENV}"
        )
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise SmokeFailure(f"model path is not a directory: {path}")
    if not (path / "config.json").is_file():
        raise SmokeFailure(f"model directory has no config.json: {path}")
    return path


def _validate_runtime(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    if device.type != "cuda":
        raise SmokeFailure(f"this baseline requires CUDA, got device={device}")
    if device.index not in (None, 0):
        raise SmokeFailure(f"single-GPU baseline only permits cuda or cuda:0, got {device}")
    if not torch.cuda.is_available():
        raise SmokeFailure("CUDA is unavailable")
    if torch.version.cuda is None:
        raise SmokeFailure("installed PyTorch is CPU-only (torch.version.cuda is None)")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise SmokeFailure(
            "BF16 was requested but torch.cuda.is_bf16_supported() is false; "
            "rerun explicitly with --dtype float16 only after recording this failure"
        )
    torch.cuda.set_device(0)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "cudnn": torch.backends.cudnn.version(),
    }


def _parameter_summary(hf_model: torch.nn.Module) -> dict[str, Any]:
    dtype_counts: dict[str, int] = {}
    device_counts: dict[str, int] = {}
    for parameter in hf_model.parameters():
        n = parameter.numel()
        dtype_counts[str(parameter.dtype)] = dtype_counts.get(str(parameter.dtype), 0) + n
        device_counts[str(parameter.device)] = (
            device_counts.get(str(parameter.device), 0) + n
        )
    return {"dtype_parameter_counts": dtype_counts, "device_parameter_counts": device_counts}


def _validate_model_placement(hf_model: torch.nn.Module, device: torch.device) -> None:
    if getattr(hf_model, "is_quantized", False):
        raise SmokeFailure("quantized models are not permitted for this baseline")
    if getattr(hf_model.config, "quantization_config", None) is not None:
        raise SmokeFailure("model config contains quantization_config")
    devices = {parameter.device for parameter in hf_model.parameters()}
    expected_index = 0 if device.index is None else device.index
    wrong = sorted(str(d) for d in devices if d.type != "cuda" or d.index != expected_index)
    if wrong:
        raise SmokeFailure(f"model has parameters outside cuda:{expected_index}: {wrong}")


def _special_tokens(tokenizer: Any) -> dict[str, Any]:
    names = ("bos", "eos", "pad", "unk", "sep", "cls", "mask")
    return {
        name: {
            "token": getattr(tokenizer, f"{name}_token", None),
            "id": getattr(tokenizer, f"{name}_token_id", None),
        }
        for name in names
    }


def _token_rows(tokenizer: Any, input_ids: torch.Tensor) -> list[dict[str, Any]]:
    rows = []
    for index, token_id in enumerate(input_ids[0].tolist()):
        rows.append(
            {
                "index": index,
                "token_id": token_id,
                "decoded_fragment": tokenizer.decode(
                    [token_id], clean_up_tokenization_spaces=False
                ),
            }
        )
    return rows


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    """Return global and per-position metrics without applying loose tolerances."""
    shape_match = reference.shape == candidate.shape
    if not shape_match:
        return {
            "shape_match": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
        }

    ref = reference.float()
    got = candidate.float()
    difference = got - ref
    ref_top1 = ref.argmax(dim=-1)
    got_top1 = got.argmax(dim=-1)
    ref_top5 = ref.topk(5, dim=-1).indices
    got_top5 = got.topk(5, dim=-1).indices
    overlaps = []
    per_position = []
    for position in range(ref.shape[1]):
        overlap = len(set(ref_top5[0, position].tolist()) & set(got_top5[0, position].tolist()))
        overlaps.append(overlap)
        pos_ref = ref[0, position]
        pos_got = got[0, position]
        pos_diff = difference[0, position]
        per_position.append(
            {
                "position": position,
                "top1_reference": int(ref_top1[0, position]),
                "top1_candidate": int(got_top1[0, position]),
                "top1_match": bool(ref_top1[0, position] == got_top1[0, position]),
                "top5_overlap": overlap,
                "max_absolute_error": pos_diff.abs().max().item(),
                "mean_absolute_error": pos_diff.abs().mean().item(),
                "relative_l2_error": (
                    pos_diff.norm() / pos_ref.norm().clamp_min(torch.finfo(torch.float32).tiny)
                ).item(),
                "cosine_similarity": F.cosine_similarity(
                    pos_ref.unsqueeze(0), pos_got.unsqueeze(0)
                ).item(),
            }
        )

    top1_matches = ref_top1 == got_top1
    finite_ref = torch.isfinite(ref)
    finite_got = torch.isfinite(got)
    return {
        "shape_match": True,
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "top1_match_count": int(top1_matches.sum()),
        "top1_total": top1_matches.numel(),
        "top1_match_fraction": top1_matches.float().mean().item(),
        "top5_overlap_min": min(overlaps),
        "top5_overlap_mean": sum(overlaps) / len(overlaps),
        "maximum_absolute_error": difference.abs().max().item(),
        "mean_absolute_error": difference.abs().mean().item(),
        "relative_l2_error": (
            difference.norm() / ref.norm().clamp_min(torch.finfo(torch.float32).tiny)
        ).item(),
        "cosine_similarity": F.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item(),
        "reference_nan_count": int(torch.isnan(ref).sum()),
        "reference_inf_count": int(torch.isinf(ref).sum()),
        "candidate_nan_count": int(torch.isnan(got).sum()),
        "candidate_inf_count": int(torch.isinf(got).sum()),
        "reference_finite_fraction": finite_ref.float().mean().item(),
        "candidate_finite_fraction": finite_got.float().mean().item(),
        "per_position": per_position,
    }


def gradient_statistics(gradient: torch.Tensor) -> dict[str, Any]:
    values = gradient.float()
    finite = torch.isfinite(values)
    return {
        "shape": list(gradient.shape),
        "dtype": str(gradient.dtype),
        "min": values.min().item(),
        "max": values.max().item(),
        "mean": values.mean().item(),
        "standard_deviation": values.std(unbiased=False).item(),
        "l2_norm": values.norm().item(),
        "nonzero_fraction": (values != 0).float().mean().item(),
        "nan_count": int(torch.isnan(values).sum()),
        "inf_count": int(torch.isinf(values).sum()),
        "finite_fraction": finite.float().mean().item(),
    }


def compare_gradients(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    ref = reference.float()
    got = candidate.float()
    difference = got - ref
    denominator = ref.norm().clamp_min(torch.finfo(torch.float32).tiny)
    return {
        "maximum_absolute_error": difference.abs().max().item(),
        "mean_absolute_error": difference.abs().mean().item(),
        "relative_l2_error": (difference.norm() / denominator).item(),
        "cosine_similarity": F.cosine_similarity(
            ref.flatten(), got.flatten(), dim=0
        ).item(),
        "exactly_equal": bool(torch.equal(reference, candidate)),
    }


def _selected_activation_gradients(
    model: jlens.LensModel,
    input_ids: torch.Tensor,
    *,
    source_layer: int,
    target_layer: int,
    target_position: int,
    output_dimensions: list[int],
    batch_replication: int,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Capture selected Jacobian rows without constructing a full matrix."""
    if batch_replication < 1:
        raise SmokeFailure("batch_replication must be positive")
    with (
        jlens.ActivationRecorder(
            model.layers,
            at=[source_layer, target_layer],
            start_graph_at=source_layer,
        ) as recorder,
        torch.enable_grad(),
    ):
        model.forward(input_ids.expand(batch_replication, -1))
        source = recorder.activations[source_layer]
        target = recorder.activations[target_layer]
        graph_state = {
            "source_requires_grad": source.requires_grad,
            "source_is_leaf": source.is_leaf,
            "target_requires_grad": target.requires_grad,
            "target_has_grad_fn": target.grad_fn is not None,
            "source_shape": list(source.shape),
            "target_shape": list(target.shape),
        }
        if not source.requires_grad:
            raise SmokeFailure("source activation does not require gradients")
        if not target.requires_grad or target.grad_fn is None:
            raise SmokeFailure("target activation is not connected to an autograd graph")

        seq_len = target.shape[1]
        resolved_position = (
            target_position + seq_len if target_position < 0 else target_position
        )
        if not 0 <= resolved_position < seq_len:
            raise SmokeFailure(
                f"target_position={target_position} resolves outside sequence length {seq_len}"
            )
        bad_dimensions = [
            dim for dim in output_dimensions if not 0 <= dim < target.shape[-1]
        ]
        if bad_dimensions:
            raise SmokeFailure(f"output dimensions out of range: {bad_dimensions}")

        gradients: dict[int, torch.Tensor] = {}
        for index, dimension in enumerate(output_dimensions):
            cotangent = torch.zeros_like(target)
            cotangent[:, resolved_position, dimension] = 1.0
            (gradient,) = torch.autograd.grad(
                outputs=target,
                inputs=(source,),
                grad_outputs=cotangent,
                retain_graph=index < len(output_dimensions) - 1,
                allow_unused=True,
            )
            if gradient is None:
                raise SmokeFailure(
                    f"gradient is None for output dimension {dimension}"
                )
            if gradient.shape != source.shape:
                raise SmokeFailure(
                    f"gradient shape {tuple(gradient.shape)} != source shape "
                    f"{tuple(source.shape)}"
                )
            first = gradient[0].detach().float().cpu()
            stats = gradient_statistics(first)
            if stats["nan_count"] or stats["inf_count"]:
                raise SmokeFailure(
                    f"gradient for output dimension {dimension} contains NaN/Inf"
                )
            if stats["l2_norm"] == 0.0 or stats["nonzero_fraction"] == 0.0:
                raise SmokeFailure(
                    f"gradient for output dimension {dimension} is all zero"
                )
            gradients[dimension] = first

    graph_state["resolved_target_position"] = resolved_position
    return gradients, graph_state


def _default_output_dimensions(d_model: int) -> list[int]:
    dimensions = [0, d_model // 3, (2 * d_model) // 3, d_model - 1]
    if len(set(dimensions)) != 4:
        raise SmokeFailure(f"hidden size {d_model} cannot provide four dimensions")
    return dimensions


def _validate_gradient_set(gradients: dict[int, torch.Tensor], label: str) -> None:
    dimensions = sorted(gradients)
    for left_index, left in enumerate(dimensions):
        for right in dimensions[left_index + 1 :]:
            if torch.equal(gradients[left], gradients[right]):
                raise SmokeFailure(
                    f"{label}: output dimensions {left} and {right} have identical gradients"
                )


def run_gradient_microtest(
    model: jlens.LensModel,
    prompt: str,
    *,
    source_layer: int,
    target_layer: int,
    target_position: int | None,
    telemetry: TelemetryRecorder,
    dtype_name: str,
) -> dict[str, Any]:
    untruncated_ids = model.tokenizer(prompt, return_tensors="pt").input_ids.to(
        model.encode("x", max_length=1).device
    )
    seq_len = untruncated_ids.shape[1]
    if not 32 <= seq_len <= 64:
        raise SmokeFailure(
            f"gradient prompt must tokenize to 32-64 tokens without truncation; got {seq_len}"
        )
    input_ids = model.encode(prompt, max_length=64)
    if not torch.equal(input_ids, untruncated_ids):
        raise SmokeFailure("gradient prompt tokenization changed in model.encode")
    resolved_target = seq_len // 2 if target_position is None else target_position
    dimensions = _default_output_dimensions(model.d_model)

    runs: dict[str, dict[int, torch.Tensor]] = {}
    graph_states: dict[str, Any] = {}
    for label, batch_replication in (
        ("batch1_repeat1", 1),
        ("batch1_repeat2", 1),
        ("batch2", 2),
    ):
        with telemetry.measure(
            "gradient_microtest",
            run=label,
            prompt_token_count=seq_len,
            dtype=dtype_name,
            batch_replication=batch_replication,
            source_layer=source_layer,
            target_layer=target_layer,
            target_position=resolved_target,
            output_dimensions=dimensions,
        ):
            gradients, graph_state = _selected_activation_gradients(
                model,
                input_ids,
                source_layer=source_layer,
                target_layer=target_layer,
                target_position=resolved_target,
                output_dimensions=dimensions,
                batch_replication=batch_replication,
            )
        _validate_gradient_set(gradients, label)
        runs[label] = gradients
        graph_states[label] = graph_state

    comparisons = []
    gradient_rows = []
    for dimension in dimensions:
        for label in runs:
            gradient_rows.append(
                {
                    "run": label,
                    "batch_replication": 2 if label == "batch2" else 1,
                    "output_dimension": dimension,
                    "statistics": gradient_statistics(runs[label][dimension]),
                }
            )
        repeat_metrics = compare_gradients(
            runs["batch1_repeat1"][dimension], runs["batch1_repeat2"][dimension]
        )
        batch_metrics = compare_gradients(
            runs["batch1_repeat1"][dimension], runs["batch2"][dimension]
        )
        comparisons.append(
            {
                "output_dimension": dimension,
                "repeat_comparison": repeat_metrics,
                "batch1_vs_batch2": batch_metrics,
            }
        )
        if repeat_metrics["relative_l2_error"] > REPEAT_RELATIVE_L2_LIMIT:
            raise SmokeFailure(
                f"gradient repeat instability for dimension {dimension}: "
                f"relative L2={repeat_metrics['relative_l2_error']:.3e}"
            )
        if (
            batch_metrics["relative_l2_error"] > BATCH_RELATIVE_L2_LIMIT
            or batch_metrics["cosine_similarity"] < BATCH_COSINE_MINIMUM
        ):
            raise SmokeFailure(
                f"batch=1 versus batch=2 gradient mismatch for dimension {dimension}: "
                f"relative L2={batch_metrics['relative_l2_error']:.3e}, "
                f"cosine={batch_metrics['cosine_similarity']:.6f}"
            )

    result = {
        "prompt": prompt,
        "token_ids": input_ids[0].tolist(),
        "token_rows": _token_rows(model.tokenizer, input_ids),
        "token_count": seq_len,
        "source_layer": source_layer,
        "target_layer": target_layer,
        "target_position": graph_states["batch1_repeat1"][
            "resolved_target_position"
        ],
        "output_dimensions": dimensions,
        "graph_states": graph_states,
        "gradients": gradient_rows,
        "stability_comparisons": comparisons,
        "thresholds": {
            "repeat_relative_l2_limit": REPEAT_RELATIVE_L2_LIMIT,
            "batch_relative_l2_limit": BATCH_RELATIVE_L2_LIMIT,
            "batch_cosine_minimum": BATCH_COSINE_MINIMUM,
        },
    }
    print(json.dumps({"event": "gradient_microtest", **result}, ensure_ascii=False))
    return result


def run_causality_check(
    model: jlens.LensModel,
    input_ids: torch.Tensor,
    *,
    source_layer: int,
    target_layer: int,
    output_dimension: int,
    telemetry: TelemetryRecorder | None = None,
    dtype_name: str | None = None,
) -> dict[str, Any]:
    seq_len = input_ids.shape[1]
    target_positions = sorted({seq_len // 3, seq_len // 2, (2 * seq_len) // 3})
    rows = []
    for target_position in target_positions:
        measurement = (
            telemetry.measure(
                "causality_check",
                prompt_token_count=seq_len,
                dtype=dtype_name,
                batch_replication=1,
                source_layer=source_layer,
                target_layer=target_layer,
                target_position=target_position,
                output_dimensions=[output_dimension],
            )
            if telemetry is not None
            else contextlib.nullcontext()
        )
        with measurement:
            gradients, _ = _selected_activation_gradients(
                model,
                input_ids,
                source_layer=source_layer,
                target_layer=target_layer,
                target_position=target_position,
                output_dimensions=[output_dimension],
                batch_replication=1,
            )
        gradient = gradients[output_dimension]
        position_norms = gradient.norm(dim=-1)
        source_positions = sorted(
            {
                0,
                target_position // 2,
                target_position,
                min(target_position + 1, seq_len - 1),
                seq_len - 1,
            }
        )
        samples = [
            {
                "source_position": source_position,
                "relation": (
                    "allowed_source_not_after_target"
                    if source_position <= target_position
                    else "forbidden_future_source"
                ),
                "gradient_norm": position_norms[source_position].item(),
            }
            for source_position in source_positions
        ]
        allowed = position_norms[: target_position + 1]
        forbidden = position_norms[target_position + 1 :]
        allowed_max = allowed.max().item()
        forbidden_max = forbidden.max().item() if forbidden.numel() else 0.0
        ratio = forbidden_max / max(allowed_max, torch.finfo(torch.float32).tiny)
        row = {
            "target_position": target_position,
            "samples": samples,
            "allowed_max_norm": allowed_max,
            "forbidden_future_max_norm": forbidden_max,
            "forbidden_to_allowed_ratio": ratio,
        }
        rows.append(row)
        if allowed_max == 0.0:
            raise SmokeFailure(
                f"causality check target {target_position} has no allowed dependency"
            )
        if ratio > CAUSAL_FORBIDDEN_RATIO_LIMIT:
            raise SmokeFailure(
                f"causal direction failed at target {target_position}: future/allowed "
                f"gradient ratio={ratio:.3e}"
            )

    result = {
        "source_layer": source_layer,
        "target_layer": target_layer,
        "output_dimension": output_dimension,
        "token_count": seq_len,
        "checks": rows,
        "forbidden_to_allowed_ratio_limit": CAUSAL_FORBIDDEN_RATIO_LIMIT,
    }
    print(json.dumps({"event": "causality_check", **result}, ensure_ascii=False))
    return result


def _validate_equivalence(metrics: dict[str, Any], case_name: str) -> None:
    if not metrics["shape_match"]:
        raise SmokeFailure(
            f"{case_name}: wrapper logits shape differs from HuggingFace logits"
        )
    nonfinite = sum(
        metrics[key]
        for key in (
            "reference_nan_count",
            "reference_inf_count",
            "candidate_nan_count",
            "candidate_inf_count",
        )
    )
    if nonfinite:
        raise SmokeFailure(f"{case_name}: logits contain {nonfinite} NaN/Inf values")
    # These are deliberately strict ranking invariants, not relaxed numerical
    # tolerances. Raw numerical errors are printed before this check runs.
    if metrics["top1_match_count"] != metrics["top1_total"]:
        raise SmokeFailure(
            f"{case_name}: top-1 differs at "
            f"{metrics['top1_total'] - metrics['top1_match_count']} positions"
        )
    if metrics["top5_overlap_min"] != 5:
        raise SmokeFailure(
            f"{case_name}: top-5 set differs (minimum overlap "
            f"{metrics['top5_overlap_min']}/5)"
        )


def summarize_bos_control(
    comparisons: list[dict[str, Any]],
    *,
    tokenizer_bos_token_id: int | None,
    config_bos_token_id: int | None,
) -> dict[str, Any]:
    by_case: dict[str, dict[bool, list[int]]] = {}
    for comparison in comparisons:
        by_case.setdefault(comparison["case"], {})[comparison["force_bos"]] = (
            comparison["token_ids"]
        )
    case_results = []
    for case, variants in sorted(by_case.items()):
        if set(variants) != {False, True}:
            raise SmokeFailure(f"BOS control is missing an on/off variant for {case}")
        case_results.append(
            {
                "case": case,
                "token_ids_changed": variants[False] != variants[True],
                "without_bos_prefix": variants[False][:3],
                "with_bos_prefix": variants[True][:3],
            }
        )
    any_effective = any(row["token_ids_changed"] for row in case_results)
    if tokenizer_bos_token_id is None:
        status = "unsupported_tokenizer_has_no_bos_token_id"
    elif not any_effective:
        raise SmokeFailure(
            "force_bos had no tokenization effect even though tokenizer.bos_token_id "
            f"is {tokenizer_bos_token_id}"
        )
    else:
        status = "effective"
    result = {
        "status": status,
        "tokenizer_bos_token_id": tokenizer_bos_token_id,
        "config_bos_token_id": config_bos_token_id,
        "any_tokenization_effect": any_effective,
        "cases": case_results,
    }
    print(json.dumps({"event": "bos_control", **result}, ensure_ascii=False))
    return result


def _load_tokenizer(model_path: Path, force_bos: bool) -> Any:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    if hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = force_bos
    return tokenizer


@torch.no_grad()
def _equivalence_case(
    hf_model: torch.nn.Module,
    model_path: Path,
    prompt: str,
    case_name: str,
    force_bos: bool,
    telemetry: TelemetryRecorder,
    dtype_name: str,
) -> dict[str, Any]:
    tokenizer = _load_tokenizer(model_path, force_bos)
    model = jlens.from_hf(
        hf_model, tokenizer, compile=False, force_bos=force_bos
    )
    input_ids = model.encode(prompt, max_length=512)
    tokens = _token_rows(tokenizer, input_ids)
    print(
        json.dumps(
            {
                "event": "tokens",
                "case": case_name,
                "force_bos": force_bos,
                "tokenizer_add_bos_token": getattr(tokenizer, "add_bos_token", None),
                "tokens": tokens,
            },
            ensure_ascii=False,
        )
    )
    final_layer = model.n_layers - 1
    with telemetry.measure(
        "wrapper_equivalence",
        case=case_name,
        force_bos=force_bos,
        prompt_token_count=input_ids.shape[1],
        dtype=dtype_name,
        batch_replication=1,
        source_layer=final_layer,
        target_layer=final_layer,
        target_position="all",
    ):
        reference = hf_model(input_ids=input_ids, use_cache=False).logits
        with jlens.ActivationRecorder(model.layers, at=[final_layer]) as recorder:
            model.forward(input_ids)
        candidate = model.unembed(recorder.activations[final_layer])
        metrics = compare_logits(reference, candidate)
    result = {
        "case": case_name,
        "force_bos": force_bos,
        "prompt": prompt,
        "token_ids": input_ids[0].tolist(),
        "token_rows": tokens,
        "metrics": metrics,
    }
    print(json.dumps({"event": "logit_comparison", **result}, ensure_ascii=False))
    _validate_equivalence(metrics, case_name=f"{case_name}/force_bos={force_bos}")
    return result


def _model_metadata(
    model_path: Path,
    config: Any,
    text_config: Any,
    hf_model: torch.nn.Module,
    model: jlens.HFLensModel,
    tokenizer: Any,
) -> dict[str, Any]:
    vocab_size = getattr(text_config, "vocab_size", None)
    if model.n_layers != text_config.num_hidden_layers:
        raise SmokeFailure(
            f"wrapper n_layers={model.n_layers} != text config "
            f"num_hidden_layers={text_config.num_hidden_layers}"
        )
    if model.d_model != text_config.hidden_size:
        raise SmokeFailure(
            f"wrapper d_model={model.d_model} != text config "
            f"hidden_size={text_config.hidden_size}"
        )
    output_embeddings = hf_model.get_output_embeddings()
    input_embeddings = hf_model.get_input_embeddings()
    tied = (
        output_embeddings is not None
        and input_embeddings is not None
        and output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    )
    return {
        "model_path": str(model_path),
        "config_class": type(config).__name__,
        "config_model_type": getattr(config, "model_type", None),
        "config": _jsonable_config(config),
        "text_config_class": type(text_config).__name__,
        "text_config": _jsonable_config(text_config),
        "layout": {
            "path": model.layout.path,
            "layers": model.layout.layers,
            "norm": model.layout.norm,
            "embed": model.layout.embed,
            "lm_head": model.layout.lm_head,
        },
        "n_layers": model.n_layers,
        "hidden_size": model.d_model,
        "vocabulary_size": vocab_size,
        "parameter_summary": _parameter_summary(hf_model),
        "tokenizer_class": type(tokenizer).__name__,
        "special_tokens": _special_tokens(tokenizer),
        "tied_input_output_embeddings": tied,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_files(model_path: Path, files: list[Path]) -> dict[str, Any]:
    entries = []
    aggregate = hashlib.sha256()
    for path in sorted(set(files)):
        relative = path.relative_to(model_path).as_posix()
        size = path.stat().st_size
        file_hash = _sha256_file(path)
        entries.append({"path": relative, "size_bytes": size, "sha256": file_hash})
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(file_hash.encode("ascii"))
        aggregate.update(b"\n")
    return {"sha256": aggregate.hexdigest(), "files": entries}


def _model_fingerprints(model_path: Path) -> dict[str, Any]:
    if list(model_path.rglob("*.gguf")):
        raise SmokeFailure("GGUF files are not permitted for this baseline")
    weights = [
        *model_path.glob("*.safetensors"),
        *model_path.glob("pytorch_model*.bin"),
    ]
    if not weights:
        raise SmokeFailure("no HuggingFace safetensors or pytorch_model*.bin weights found")
    model_control = [
        path
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
        if (path := model_path / name).is_file()
    ]
    tokenizer_files = [
        path
        for path in model_path.iterdir()
        if path.is_file()
        and (
            path.name.startswith("tokenizer")
            or path.name.startswith("vocab")
            or path.name.startswith("merges")
            or path.name in {"special_tokens_map.json", "added_tokens.json"}
        )
    ]
    revision = None
    if model_path.parent.name == "snapshots" and len(model_path.name) == 40:
        revision = model_path.name
    return {
        "detected_snapshot_revision": revision,
        "model": _fingerprint_files(model_path, [*model_control, *weights]),
        "tokenizer": _fingerprint_files(model_path, tokenizer_files),
    }


def _git_state() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    status = git("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "diff_status": status.splitlines() if status else [],
        "clean": not status,
    }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)
    print(
        json.dumps(
            {"event": "manifest_written", "path": str(path)}, ensure_ascii=False
        )
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--gradient-prompt", default=DEFAULT_GRADIENT_PROMPT)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-layer", type=int)
    parser.add_argument("--target-layer", type=int)
    parser.add_argument("--target-position", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    model_path = _resolve_model_path(args.model_path)
    dtype = _dtype_from_name(args.dtype)
    device = torch.device(args.device)
    runtime = _validate_runtime(device, dtype)
    telemetry = TelemetryRecorder()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(json.dumps({"event": "runtime", **runtime}, ensure_ascii=False))
    print(json.dumps({"event": "model_path", "path": str(model_path)}))

    with telemetry.measure(
        "local_model_fingerprint",
        prompt_token_count=None,
        dtype=str(dtype),
        batch_replication=None,
        source_layer=None,
        target_layer=None,
        target_position=None,
    ):
        fingerprints = _model_fingerprints(model_path)
    with telemetry.measure(
        "model_load",
        prompt_token_count=None,
        dtype=str(dtype),
        batch_replication=None,
        source_layer=None,
        target_layer=None,
        target_position=None,
    ):
        config = transformers.AutoConfig.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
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
    text_config = config.get_text_config()
    metadata = _model_metadata(
        model_path, config, text_config, hf_model, model, tokenizer
    )
    print(json.dumps({"event": "model_metadata", **metadata}, ensure_ascii=False))

    prompts = (("plain", args.prompt), *PROMPT_CASES)
    comparisons = []
    for force_bos in (False, True):
        for case_name, prompt in prompts:
            comparisons.append(
                _equivalence_case(
                    hf_model,
                    model_path,
                    prompt,
                    case_name,
                    force_bos,
                    telemetry,
                    str(dtype),
                )
            )

    print(
        json.dumps(
            {
                "event": "wrapper_equivalence_complete",
                "cases": len(comparisons),
                "status": "passed",
            }
        )
    )
    bos_control = summarize_bos_control(
        comparisons,
        tokenizer_bos_token_id=getattr(tokenizer, "bos_token_id", None),
        config_bos_token_id=getattr(text_config, "bos_token_id", None),
    )

    target_layer = (
        model.n_layers - 1 if args.target_layer is None else args.target_layer
    )
    source_layer = (
        target_layer - 1 if args.source_layer is None else args.source_layer
    )
    if not 0 <= source_layer < target_layer < model.n_layers:
        raise SmokeFailure(
            "gradient layers must satisfy "
            f"0 <= source_layer < target_layer < {model.n_layers}; got "
            f"source={source_layer}, target={target_layer}"
        )
    gradient_result = run_gradient_microtest(
        model,
        args.gradient_prompt,
        source_layer=source_layer,
        target_layer=target_layer,
        target_position=args.target_position,
        telemetry=telemetry,
        dtype_name=str(dtype),
    )
    gradient_ids = torch.tensor(
        [gradient_result["token_ids"]], dtype=torch.long, device=model.input_device
    )
    causality_result = run_causality_check(
        model,
        gradient_ids,
        source_layer=source_layer,
        target_layer=target_layer,
        output_dimension=gradient_result["output_dimensions"][0],
        telemetry=telemetry,
        dtype_name=str(dtype),
    )
    print(
        json.dumps(
            {
                "event": "gradient_and_causality_complete",
                "status": "passed",
            }
        )
    )
    manifest = {
        "schema_version": 1,
        "status": "passed",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "command": [sys.executable, *sys.argv],
        "git": _git_state(),
        "runtime": runtime,
        "execution_policy": {
            "local_files_only": True,
            "trust_remote_code": False,
            "compile": False,
            "device_map": None,
            "quantized": False,
            "complete_jacobian_computed": False,
        },
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "model_path": str(model_path),
        "model_fingerprints": fingerprints,
        "config_commit_hash": getattr(config, "_commit_hash", None),
        "model_metadata": metadata,
        "wrapper_logit_comparisons": comparisons,
        "bos_control": bos_control,
        "gradient_microtest": gradient_result,
        "causality_check": causality_result,
        "resource_telemetry": telemetry.records,
    }
    _write_manifest(args.manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
