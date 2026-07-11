"""Strict engineering helpers for the five-prompt Jacobian baseline."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
import time
import warnings
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import psutil
import torch

import jlens
from experiments.single_jacobian_utils import (
    ESTIMATOR_VERSION,
    ProgressCapture,
    compare_full_matrices,
)
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens
from jlens.protocol import LensModel

CUDA_RESERVED_LIMIT_BYTES = 14 * 1024**3


def compact_matrix_statistics(matrix: torch.Tensor) -> dict[str, Any]:
    values = matrix.float()
    diagonal = values.diagonal()
    square_sum = values.square().sum(dtype=torch.float64)
    row_norms = values.norm(dim=1)
    return {
        "shape": list(values.shape),
        "dtype": str(matrix.dtype),
        "device": str(matrix.device),
        "finite_fraction": torch.isfinite(values).float().mean().item(),
        "nan_count": int(torch.isnan(values).sum()),
        "inf_count": int(torch.isinf(values).sum()),
        "frobenius_norm": values.norm().item(),
        "diagonal_frobenius_energy_ratio": (
            diagonal.square().sum(dtype=torch.float64) / square_sum
        ).item(),
        "row_l2_norm": {
            "min": row_norms.min().item(),
            "median": row_norms.median().item(),
            "mean": row_norms.mean().item(),
            "max": row_norms.max().item(),
        },
    }


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    packed = b"".join(struct.pack("<q", token_id) for token_id in token_ids)
    return hashlib.sha256(packed).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_frozen_corpus(
    path: Path, tokenizer: Any
) -> tuple[dict[str, Any], list[str], str]:
    """Load a frozen corpus and reject any tokenizer or content drift."""
    raw_bytes = path.read_bytes()
    corpus = json.loads(raw_bytes)
    policy = corpus["tokenizer_policy"]
    if policy != {
        "force_bos": False,
        "max_seq_len": 64,
        "skip_first": 16,
        "required_token_count": 45,
        "source_positions": list(range(16, 44)),
        "target_positions": list(range(16, 44)),
        "source_position_count": 28,
        "target_position_count": 28,
        "target_reduction": "sum",
        "source_reduction": "mean",
    }:
        raise ValueError("frozen corpus token/position policy changed")
    prompts = corpus["prompts"]
    if len(prompts) != 5:
        raise ValueError(f"expected five frozen prompts, found {len(prompts)}")
    ids = [entry["prompt_id"] for entry in prompts]
    texts = [entry["raw_text"] for entry in prompts]
    if len(set(ids)) != 5 or len(set(texts)) != 5:
        raise ValueError("frozen prompts and prompt IDs must be unique")

    for entry in prompts:
        text = entry["raw_text"]
        token_ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
        fragments = [
            tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ]
        if token_ids != entry["token_ids"]:
            raise ValueError(f"retokenization mismatch for {entry['prompt_id']}")
        if fragments != entry["decoded_fragments"]:
            raise ValueError(f"decoded-fragment mismatch for {entry['prompt_id']}")
        if len(token_ids) != 45 or entry["token_count"] != 45:
            raise ValueError(f"{entry['prompt_id']} is not exactly 45 tokens")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != entry[
            "raw_text_sha256"
        ]:
            raise ValueError(f"raw-text hash mismatch for {entry['prompt_id']}")
        if token_ids_sha256(token_ids) != entry["token_ids_sha256"]:
            raise ValueError(f"token-ID hash mismatch for {entry['prompt_id']}")
    return corpus, texts, hashlib.sha256(raw_bytes).hexdigest()


def direct_estimator_rows_batched(
    model: LensModel,
    input_ids: torch.Tensor,
    *,
    source_layer: int,
    target_layer: int,
    source_positions: list[int],
    target_positions: list[int],
    output_dimensions: list[int],
    batch_replication: int,
) -> dict[int, torch.Tensor]:
    """Direct rows using the same batch layout as the full estimator.

    Each selected dimension is evaluated in its natural consecutive
    ``batch_replication`` group, so batch=4 dimension 853 uses the same batch
    slot and surrounding cotangents as the full dim_batch=4 estimator.
    """
    if batch_replication <= 0:
        raise ValueError("batch_replication must be positive")
    dimensions = sorted(set(output_dimensions))
    if any(dimension < 0 or dimension >= model.d_model for dimension in dimensions):
        raise ValueError("output dimension outside model width")
    group_starts = sorted(
        {dimension // batch_replication * batch_replication for dimension in dimensions}
    )
    with (
        ActivationRecorder(
            model.layers,
            at=[source_layer, target_layer],
            start_graph_at=source_layer,
        ) as recorder,
        torch.enable_grad(),
    ):
        model.forward(input_ids.expand(batch_replication, -1))
        source = recorder.activations[source_layer]
        target = recorder.activations[target_layer]
        if not source.requires_grad:
            raise RuntimeError("source activation does not require gradients")
        if not target.requires_grad or target.grad_fn is None:
            raise RuntimeError("target activation is disconnected from autograd")
        target_index = torch.tensor(
            target_positions, dtype=torch.long, device=target.device
        )
        source_index = torch.tensor(
            source_positions, dtype=torch.long, device=source.device
        )
        rows: dict[int, torch.Tensor] = {}
        for group_index, dim_start in enumerate(group_starts):
            n_dims = min(batch_replication, model.d_model - dim_start)
            cotangent = torch.zeros_like(target)
            batch_indices = torch.arange(n_dims, device=target.device)
            cotangent[
                batch_indices[:, None],
                target_index[None, :],
                dim_start + batch_indices[:, None],
            ] = 1.0
            (gradient,) = torch.autograd.grad(
                outputs=target,
                inputs=(source,),
                grad_outputs=cotangent,
                retain_graph=group_index < len(group_starts) - 1,
                allow_unused=True,
            )
            if gradient is None:
                raise RuntimeError(f"gradient is None for group {dim_start}")
            if not torch.isfinite(gradient).all():
                raise RuntimeError(f"gradient has NaN/Inf for group {dim_start}")
            for dimension in dimensions:
                if dim_start <= dimension < dim_start + n_dims:
                    batch_index = dimension - dim_start
                    row = (
                        gradient[batch_index, source_index, :]
                        .float()
                        .mean(dim=0)
                        .cpu()
                    )
                    if torch.count_nonzero(row) == 0:
                        raise RuntimeError(f"row {dimension} is all zero")
                    rows[dimension] = row
    if sorted(rows) != dimensions:
        raise RuntimeError("not all requested direct rows were produced")
    return rows


def measure_direct_rows(*args: Any, **kwargs: Any) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    rows = direct_estimator_rows_batched(*args, **kwargs)
    resource = {
        "wall_clock_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "batch_replication": kwargs["batch_replication"],
    }
    if resource["cuda_peak_reserved_bytes"] > CUDA_RESERVED_LIMIT_BYTES:
        raise RuntimeError("CUDA reserved memory exceeded 14 GiB")
    return rows, resource


def compute_prompt_jacobians(
    model: LensModel,
    prompt: str,
    *,
    source_layers: list[int],
    target_layer: int,
    dim_batch: int,
    max_seq_len: int,
    skip_first: int,
) -> tuple[dict[int, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Run the original per-prompt estimator with telemetry and hard gates."""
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
    started = time.perf_counter()
    captured_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            matrices, seq_len, n_valid = jlens.jacobian_for_prompt(
                model,
                prompt,
                source_layers=source_layers,
                target_layer=target_layer,
                dim_batch=dim_batch,
                max_seq_len=max_seq_len,
                skip_first=skip_first,
            )
            captured_warnings = [str(record.message) for record in records]
    finally:
        logger.removeHandler(progress)
        logger.setLevel(old_level)
    backward_calls = math.ceil(model.d_model / dim_batch)
    progress.finish(backward_calls)
    for layer, matrix in matrices.items():
        if matrix.shape != (model.d_model, model.d_model):
            raise RuntimeError(f"L{layer} matrix has wrong shape {matrix.shape}")
        if matrix.dtype != torch.float32 or matrix.device.type != "cpu":
            raise RuntimeError(f"L{layer} matrix is not CPU FP32")
        if not torch.isfinite(matrix).all() or torch.count_nonzero(matrix) == 0:
            raise RuntimeError(f"L{layer} matrix is non-finite or all zero")
    resource = {
        "wall_clock_seconds": time.perf_counter() - started,
        "backward_calls": backward_calls,
        "prompt_token_count": seq_len,
        "valid_position_count": n_valid,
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
        raise RuntimeError("CUDA reserved memory exceeded 14 GiB")
    stats = {
        str(layer): compact_matrix_statistics(matrix)
        for layer, matrix in matrices.items()
    }
    return matrices, resource, stats


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def fit_with_provenance(
    model: LensModel,
    prompts: Sequence[str],
    *,
    provenance: dict[str, Any] | None,
    source_layers: list[int],
    target_layer: int,
    dim_batch: int,
    max_seq_len: int,
    skip_first: int,
    checkpoint_path: Path | None = None,
    resume: bool = True,
    checkpoint_every: int | None = 1,
    skip_invalid_prompts: bool = True,
) -> JacobianLens:
    """Experiment-level fit wrapper with exact checkpoint provenance."""
    if provenance is None:
        raise ValueError("experiment fit requires provenance")
    checkpoint_string: str | None = None
    if checkpoint_path is not None:
        checkpoint_path = checkpoint_path.resolve()
        sidecar = Path(f"{checkpoint_path}.provenance.json")
        checkpoint_exists = checkpoint_path.exists()
        if resume and checkpoint_exists:
            if not sidecar.exists():
                raise ValueError("checkpoint is missing its provenance sidecar")
            recorded = json.loads(sidecar.read_text(encoding="utf-8"))
            if recorded != provenance:
                raise ValueError("checkpoint provenance mismatch")
        else:
            _atomic_json(sidecar, provenance)
        checkpoint_string = str(checkpoint_path)
    lens = jlens.fit(
        model,
        prompts,
        source_layers=source_layers,
        target_layer=target_layer,
        dim_batch=dim_batch,
        max_seq_len=max_seq_len,
        skip_first=skip_first,
        checkpoint_path=checkpoint_string,
        checkpoint_every=checkpoint_every,
        resume=resume,
        skip_invalid_prompts=skip_invalid_prompts,
    )
    lens.provenance = deepcopy(provenance)
    return lens


def shard_provenance(
    expected_provenance: dict[str, Any], prompt_indices: list[int]
) -> dict[str, Any]:
    return {**deepcopy(expected_provenance), "shard_prompt_indices": prompt_indices}


def merge_experiment_lenses(
    lenses: Sequence[JacobianLens],
    *,
    expected_provenance: dict[str, Any] | None,
) -> JacobianLens:
    """Provenance-safe weighted shard merge for experiment artifacts."""
    if expected_provenance is None:
        raise ValueError("experiment merge requires expected_provenance")
    if not lenses:
        raise ValueError("experiment merge needs at least one shard")
    all_indices: list[int] = []
    for lens in lenses:
        if lens.provenance is None:
            raise ValueError("shard lens has no provenance")
        shard = lens.provenance
        for key, expected in expected_provenance.items():
            if shard.get(key) != expected:
                raise ValueError(f"shard provenance mismatch in field {key}")
        indices = shard.get("shard_prompt_indices")
        if not isinstance(indices, list) or lens.n_prompts != len(indices):
            raise ValueError("shard indices do not match shard prompt count")
        all_indices.extend(indices)
    expected_indices = list(range(len(expected_provenance["prompt_ids"])))
    if sorted(all_indices) != expected_indices or len(set(all_indices)) != len(
        all_indices
    ):
        raise ValueError("shards are overlapping or do not cover the frozen corpus")
    merged = JacobianLens.merge(lenses)
    merged.provenance = deepcopy(expected_provenance)
    return merged


def compare_lenses(
    candidate: JacobianLens,
    reference: JacobianLens,
    *,
    selected_dimensions: list[int],
) -> dict[str, Any]:
    if candidate.source_layers != reference.source_layers:
        raise ValueError("lens source layers differ")
    if candidate.n_prompts != reference.n_prompts:
        raise ValueError("lens prompt counts differ")
    return {
        str(layer): compare_full_matrices(
            reference.jacobians[layer],
            candidate.jacobians[layer],
            sample_rows=min(32, reference.d_model),
            seed=0,
            selected_dimensions=[
                dimension
                for dimension in selected_dimensions
                if dimension < reference.d_model
            ],
        )
        for layer in reference.source_layers
    }


def validate_lens_equivalence(
    comparisons: dict[str, dict[str, Any]],
    *,
    relative_frobenius_limit: float = 1e-6,
    cosine_minimum: float = 0.999999,
) -> None:
    for layer, metrics in comparisons.items():
        if not metrics["all_finite"]:
            raise ValueError(f"L{layer} comparison has NaN/Inf")
        if (
            metrics["relative_frobenius_error"] > relative_frobenius_limit
            or metrics["flattened_cosine_similarity"] < cosine_minimum
        ):
            raise ValueError(
                f"L{layer} equivalence failed: relative Frobenius="
                f"{metrics['relative_frobenius_error']:.3e}, cosine="
                f"{metrics['flattened_cosine_similarity']:.8f}"
            )


def ordered_fp32_mean(
    matrices: Sequence[torch.Tensor], order: Sequence[int]
) -> torch.Tensor:
    order = list(order)
    if sorted(order) != list(range(len(matrices))):
        raise ValueError("order must be a permutation of all matrix indices")
    result = torch.zeros_like(matrices[0], dtype=torch.float32, device="cpu")
    for index in order:
        result += matrices[index].float().cpu()
    return result / len(matrices)


def tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().float().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def estimator_provenance_defaults() -> dict[str, Any]:
    return {
        "model_dtype": "torch.bfloat16",
        "jacobian_accumulation_dtype": "torch.float32",
        "dim_batch": 4,
        "max_seq_len": 64,
        "skip_first": 16,
        "target_reduction": "sum",
        "source_reduction": "mean",
        "force_bos": False,
        "compile": False,
        "device_map": None,
        "local_files_only": True,
        "estimator_version": ESTIMATOR_VERSION,
    }
