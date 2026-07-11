"""Numerical and telemetry helpers for one full Jacobian experiment."""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import psutil
import torch

from jlens.fitting import valid_position_mask
from jlens.hooks import ActivationRecorder
from jlens.protocol import LensModel

ESTIMATOR_VERSION = "jlens.jacobian_for_prompt.v1-sum-targets-mean-sources"
SELECTED_DIMENSIONS = [0, 853, 1706, 2559]
_PASS_RE = re.compile(r"pass (\d+)/(\d+) \(dims (\d+)-(\d+)\)")


def position_policy(seq_len: int, skip_first: int) -> dict[str, Any]:
    mask = valid_position_mask(seq_len, skip_first=skip_first)
    positions = mask.nonzero(as_tuple=True)[0].tolist()
    return {
        "prompt_token_count": seq_len,
        "skip_first": skip_first,
        "skipped_prefix_positions": list(range(skip_first)),
        "excluded_final_position": seq_len - 1,
        "source_positions": positions,
        "target_positions": positions,
        "source_position_count": len(positions),
        "target_position_count": len(positions),
        "target_reduction": "sum",
        "source_reduction": "mean",
    }


def _distribution(values: torch.Tensor) -> dict[str, float]:
    values = values.float()
    return {
        "min": values.min().item(),
        "median": values.median().item(),
        "mean": values.mean().item(),
        "max": values.max().item(),
    }


def approximate_spectral_norm(
    matrix: torch.Tensor, *, iterations: int = 30, seed: int = 0
) -> float:
    """Deterministic power-iteration estimate of the largest singular value."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    vector = torch.randn(matrix.shape[1], generator=generator, dtype=torch.float32)
    vector /= vector.norm()
    transposed = matrix.T.contiguous()
    for _ in range(iterations):
        left = matrix @ vector
        left_norm = left.norm()
        if left_norm == 0:
            return 0.0
        left /= left_norm
        vector = transposed @ left
        vector_norm = vector.norm()
        if vector_norm == 0:
            return 0.0
        vector /= vector_norm
    return (matrix @ vector).norm().item()


def matrix_statistics(matrix: torch.Tensor) -> dict[str, Any]:
    if matrix.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {tuple(matrix.shape)}")
    values = matrix.float()
    finite = torch.isfinite(values)
    diagonal = values.diagonal()
    element_count = values.numel()
    diagonal_count = diagonal.numel()
    off_count = element_count - diagonal_count
    total_sum = values.sum(dtype=torch.float64)
    total_square_sum = values.square().sum(dtype=torch.float64)
    diagonal_sum = diagonal.sum(dtype=torch.float64)
    diagonal_square_sum = diagonal.square().sum(dtype=torch.float64)
    off_sum = total_sum - diagonal_sum
    off_square_sum = total_square_sum - diagonal_square_sum
    off_mean = off_sum / off_count
    off_variance = (off_square_sum / off_count - off_mean.square()).clamp_min(0)
    frobenius = values.norm().item()
    return {
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "device": str(matrix.device),
        "element_count": element_count,
        "finite_fraction": finite.float().mean().item(),
        "nan_count": int(torch.isnan(values).sum()),
        "inf_count": int(torch.isinf(values).sum()),
        "exact_zero_fraction": (values == 0).float().mean().item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "mean": values.mean().item(),
        "standard_deviation": values.std(unbiased=False).item(),
        "frobenius_norm": frobenius,
        "spectral_norm_power_iteration": approximate_spectral_norm(values),
        "spectral_norm_upper_bound_frobenius": frobenius,
        "diagonal": {
            "mean": diagonal.mean().item(),
            "standard_deviation": diagonal.std(unbiased=False).item(),
            "min": diagonal.min().item(),
            "max": diagonal.max().item(),
        },
        "off_diagonal": {
            "mean": off_mean.item(),
            "standard_deviation": math.sqrt(off_variance.item()),
        },
        "diagonal_frobenius_energy_ratio": (
            diagonal_square_sum / total_square_sum
        ).item(),
        "row_l2_norm": _distribution(values.norm(dim=1)),
        "column_l2_norm": _distribution(values.norm(dim=0)),
    }


def direct_estimator_rows(
    model: LensModel,
    input_ids: torch.Tensor,
    *,
    source_layer: int,
    target_layer: int,
    source_positions: list[int],
    target_positions: list[int],
    output_dimensions: list[int],
) -> dict[int, torch.Tensor]:
    """Independently reproduce selected estimator rows with direct autograd."""
    with (
        ActivationRecorder(
            model.layers,
            at=[source_layer, target_layer],
            start_graph_at=source_layer,
        ) as recorder,
        torch.enable_grad(),
    ):
        model.forward(input_ids)
        source = recorder.activations[source_layer]
        target = recorder.activations[target_layer]
        if not source.requires_grad:
            raise RuntimeError("source activation does not require gradients")
        if not target.requires_grad or target.grad_fn is None:
            raise RuntimeError("target activation is disconnected from autograd")
        target_index = torch.tensor(
            target_positions, dtype=torch.long, device=target.device
        )
        rows: dict[int, torch.Tensor] = {}
        for index, dimension in enumerate(output_dimensions):
            cotangent = torch.zeros_like(target)
            cotangent[0, target_index, dimension] = 1.0
            (gradient,) = torch.autograd.grad(
                outputs=target,
                inputs=(source,),
                grad_outputs=cotangent,
                retain_graph=index < len(output_dimensions) - 1,
                allow_unused=True,
            )
            if gradient is None:
                raise RuntimeError(f"gradient is None for dimension {dimension}")
            source_index = torch.tensor(
                source_positions, dtype=torch.long, device=gradient.device
            )
            row = gradient[0, source_index, :].float().mean(dim=0).cpu()
            if not torch.isfinite(row).all():
                raise RuntimeError(f"reference row {dimension} contains NaN/Inf")
            if torch.count_nonzero(row) == 0:
                raise RuntimeError(f"reference row {dimension} is all zero")
            rows[dimension] = row
    return rows


def causal_position_spot_check(
    model: LensModel,
    input_ids: torch.Tensor,
    *,
    source_layer: int,
    target_layer: int,
    target_positions: list[int],
    output_dimension: int = 0,
    forbidden_to_allowed_ratio_limit: float = 1e-5,
) -> dict[str, Any]:
    """Check that target positions do not depend on future source positions."""
    seq_len = input_ids.shape[1]
    if any(position < 0 or position >= seq_len - 1 for position in target_positions):
        raise ValueError(
            "causal target positions must be non-negative and leave a future position"
        )
    if output_dimension < 0 or output_dimension >= model.d_model:
        raise ValueError(f"invalid output dimension {output_dimension}")

    with (
        ActivationRecorder(
            model.layers,
            at=[source_layer, target_layer],
            start_graph_at=source_layer,
        ) as recorder,
        torch.enable_grad(),
    ):
        model.forward(input_ids)
        source = recorder.activations[source_layer]
        target = recorder.activations[target_layer]
        if not source.requires_grad:
            raise RuntimeError("causal-check source activation has no gradients")
        if not target.requires_grad or target.grad_fn is None:
            raise RuntimeError("causal-check target activation is disconnected")

        results: dict[str, Any] = {}
        for index, target_position in enumerate(target_positions):
            cotangent = torch.zeros_like(target)
            cotangent[0, target_position, output_dimension] = 1.0
            (gradient,) = torch.autograd.grad(
                outputs=target,
                inputs=(source,),
                grad_outputs=cotangent,
                retain_graph=index < len(target_positions) - 1,
                allow_unused=True,
            )
            if gradient is None:
                raise RuntimeError(
                    f"causal-check gradient is None at target {target_position}"
                )
            if not torch.isfinite(gradient).all():
                raise RuntimeError(
                    f"causal-check gradient has NaN/Inf at target {target_position}"
                )
            position_norms = gradient[0].float().norm(dim=-1)
            allowed = position_norms[: target_position + 1]
            forbidden = position_norms[target_position + 1 :]
            allowed_max = allowed.max().item()
            forbidden_max = forbidden.max().item()
            if allowed_max == 0:
                raise RuntimeError(
                    f"causal-check allowed gradient is all zero at target {target_position}"
                )
            ratio = forbidden_max / allowed_max
            if ratio > forbidden_to_allowed_ratio_limit:
                raise RuntimeError(
                    "causal direction failed at target "
                    f"{target_position}: forbidden/allowed={ratio:.3e}"
                )
            results[str(target_position)] = {
                "output_dimension": output_dimension,
                "allowed_source_positions": [0, target_position],
                "forbidden_source_positions": [target_position + 1, seq_len - 1],
                "allowed_max_gradient_norm": allowed_max,
                "allowed_current_gradient_norm": position_norms[
                    target_position
                ].item(),
                "allowed_past_max_gradient_norm": (
                    position_norms[:target_position].max().item()
                    if target_position > 0
                    else 0.0
                ),
                "forbidden_future_max_gradient_norm": forbidden_max,
                "forbidden_to_allowed_ratio": ratio,
                "all_finite": True,
            }
    return {
        "target_positions": target_positions,
        "forbidden_to_allowed_ratio_limit": forbidden_to_allowed_ratio_limit,
        "checks": results,
        "passed": True,
    }


def compare_vector_rows(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    top_k: int = 32,
) -> dict[str, Any]:
    candidate = candidate.float()
    reference = reference.float()
    difference = candidate - reference
    denominator = reference.norm().clamp_min(torch.finfo(torch.float32).tiny)
    candidate_top = set(candidate.abs().topk(min(top_k, candidate.numel())).indices.tolist())
    reference_top = set(reference.abs().topk(min(top_k, reference.numel())).indices.tolist())
    nonzero_union = (candidate != 0) | (reference != 0)
    sign_equal = torch.sign(candidate) == torch.sign(reference)
    candidate64 = candidate.double()
    reference64 = reference.double()
    cosine_raw = (
        (candidate64 * reference64).sum()
        / (candidate64.norm() * reference64.norm()).clamp_min(
            torch.finfo(torch.float64).tiny
        )
    ).item()
    cosine = max(-1.0, min(1.0, cosine_raw))
    return {
        "all_finite": bool(
            torch.isfinite(candidate).all() and torch.isfinite(reference).all()
        ),
        "maximum_absolute_error": difference.abs().max().item(),
        "mean_absolute_error": difference.abs().mean().item(),
        "relative_l2_error": (difference.norm() / denominator).item(),
        "cosine_similarity": cosine,
        "top_absolute_coordinate_k": min(top_k, candidate.numel()),
        "top_absolute_coordinate_overlap": len(candidate_top & reference_top),
        "sign_agreement_fraction_all": sign_equal.float().mean().item(),
        "sign_agreement_fraction_nonzero_union": (
            sign_equal[nonzero_union].float().mean().item()
            if nonzero_union.any()
            else 1.0
        ),
    }


def compare_selected_rows(
    matrix: torch.Tensor, references: dict[int, torch.Tensor]
) -> dict[str, Any]:
    return {
        str(dimension): compare_vector_rows(matrix[dimension], reference)
        for dimension, reference in references.items()
    }


def validate_selected_rows(
    comparisons: dict[str, dict[str, Any]],
    *,
    relative_l2_limit: float = 0.02,
    cosine_minimum: float = 0.999,
) -> None:
    for dimension, metrics in comparisons.items():
        if not metrics["all_finite"]:
            raise ValueError(f"selected row {dimension} contains NaN/Inf")
        if (
            metrics["relative_l2_error"] > relative_l2_limit
            or metrics["cosine_similarity"] < cosine_minimum
        ):
            raise ValueError(
                f"selected row {dimension} failed: relative L2="
                f"{metrics['relative_l2_error']:.3e}, cosine="
                f"{metrics['cosine_similarity']:.6f}"
            )


def compare_full_matrices(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    sample_rows: int = 32,
    seed: int = 0,
    selected_dimensions: list[int] | None = None,
) -> dict[str, Any]:
    reference = reference.float()
    candidate = candidate.float()
    if reference.shape != candidate.shape:
        raise ValueError(
            f"matrix shape mismatch: {tuple(reference.shape)} vs {tuple(candidate.shape)}"
        )
    difference = candidate - reference
    denominator = reference.norm().clamp_min(torch.finfo(torch.float32).tiny)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    count = min(sample_rows, reference.shape[0])
    sampled = torch.randperm(reference.shape[0], generator=generator)[:count].tolist()
    sampled_metrics = {
        str(row): compare_vector_rows(candidate[row], reference[row]) for row in sampled
    }
    selected_metrics = {
        str(row): compare_vector_rows(candidate[row], reference[row])
        for row in (selected_dimensions or [])
    }
    reference64 = reference.double()
    candidate64 = candidate.double()
    flattened_cosine_raw = (
        (reference64 * candidate64).sum()
        / (reference64.norm() * candidate64.norm()).clamp_min(
            torch.finfo(torch.float64).tiny
        )
    ).item()
    flattened_cosine = max(-1.0, min(1.0, flattened_cosine_raw))
    return {
        "shape": list(reference.shape),
        "all_finite": bool(
            torch.isfinite(reference).all() and torch.isfinite(candidate).all()
        ),
        "maximum_absolute_error": difference.abs().max().item(),
        "mean_absolute_error": difference.abs().mean().item(),
        "relative_frobenius_error": (difference.norm() / denominator).item(),
        "flattened_cosine_similarity": flattened_cosine,
        "sample_seed": seed,
        "sampled_rows": sampled,
        "sampled_row_metrics": sampled_metrics,
        "selected_row_metrics": selected_metrics,
    }


def validate_matrix_assembly(
    comparison: dict[str, Any],
    *,
    relative_frobenius_limit: float = 0.02,
    cosine_minimum: float = 0.999,
) -> None:
    if not comparison["all_finite"]:
        raise ValueError("matrix assembly comparison contains NaN/Inf")
    if (
        comparison["relative_frobenius_error"] > relative_frobenius_limit
        or comparison["flattened_cosine_similarity"] < cosine_minimum
    ):
        raise ValueError(
            "dim_batch assembly failed: relative Frobenius="
            f"{comparison['relative_frobenius_error']:.3e}, cosine="
            f"{comparison['flattened_cosine_similarity']:.6f}"
        )
    for row, metrics in comparison["sampled_row_metrics"].items():
        if not metrics["all_finite"]:
            raise ValueError(f"sampled row {row} contains NaN/Inf")


@dataclass
class ProgressCapture(logging.Handler):
    """Capture the estimator's existing DEBUG progress records plus resources."""

    dim_batch: int
    d_model: int
    max_reserved_bytes: int | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    peak_rss_bytes: int = 0

    def __post_init__(self) -> None:
        logging.Handler.__init__(self, level=logging.DEBUG)
        self._process = psutil.Process()
        self.started = time.perf_counter()
        self.sample(completed_dimensions=0, backward_calls=0)

    def emit(self, record: logging.LogRecord) -> None:
        match = _PASS_RE.search(record.getMessage())
        if match is None:
            return
        pass_number, _, _, dim_end = map(int, match.groups())
        self.sample(completed_dimensions=dim_end, backward_calls=pass_number)

    def sample(self, *, completed_dimensions: int, backward_calls: int) -> None:
        rss = self._process.memory_info().rss
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        event = {
            "completed_output_dimensions": completed_dimensions,
            "backward_calls": backward_calls,
            "wall_clock_seconds": time.perf_counter() - self.started,
            "cuda_memory_allocated_bytes": torch.cuda.memory_allocated(),
            "cuda_memory_reserved_bytes": torch.cuda.memory_reserved(),
            "process_rss_bytes": rss,
        }
        self.events.append(event)
        print({"event": "jacobian_progress", "dim_batch": self.dim_batch, **event})
        if (
            self.max_reserved_bytes is not None
            and event["cuda_memory_reserved_bytes"] > self.max_reserved_bytes
        ):
            raise RuntimeError(
                "CUDA reserved memory exceeded hard limit: "
                f"{event['cuda_memory_reserved_bytes']} > {self.max_reserved_bytes} bytes"
            )

    def finish(self, backward_calls: int) -> None:
        if not self.events or self.events[-1]["completed_output_dimensions"] != self.d_model:
            self.sample(
                completed_dimensions=self.d_model, backward_calls=backward_calls
            )
