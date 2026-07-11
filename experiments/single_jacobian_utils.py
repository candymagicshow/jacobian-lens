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


@dataclass
class ProgressCapture(logging.Handler):
    """Capture the estimator's existing DEBUG progress records plus resources."""

    dim_batch: int
    d_model: int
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

    def finish(self, backward_calls: int) -> None:
        if not self.events or self.events[-1]["completed_output_dimensions"] != self.d_model:
            self.sample(
                completed_dimensions=self.d_model, backward_calls=backward_calls
            )

