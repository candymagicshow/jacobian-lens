"""Independent-process validation of a saved single-Jacobian FP16 lens."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch

from experiments.single_jacobian_utils import (
    SELECTED_DIMENSIONS,
    compare_full_matrices,
    compare_vector_rows,
)
from jlens.lens import JacobianLens


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens-path", type=Path, required=True)
    parser.add_argument("--fp32-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    return parser.parse_args()


def validate_load(
    lens_path: Path, fp32_path: Path, manifest_path: Path
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["provenance"]
    lens = JacobianLens.load(
        str(lens_path), expected_provenance=expected
    )
    fp32_artifact = torch.load(fp32_path, map_location="cpu", weights_only=True)
    reference = fp32_artifact["jacobian"].float()
    if fp32_artifact["provenance"] != expected:
        raise ValueError("FP32 artifact provenance differs from manifest")
    if lens.source_layers != [expected["source_layer"]]:
        raise ValueError("loaded lens source layers differ from provenance")
    if lens.d_model != expected["hidden_size"]:
        raise ValueError("loaded lens hidden size differs from provenance")
    loaded = lens.jacobians[expected["source_layer"]]
    selected_dimensions = [
        dimension for dimension in SELECTED_DIMENSIONS if dimension < lens.d_model
    ]
    matrix_comparison = compare_full_matrices(
        reference,
        loaded,
        sample_rows=32,
        seed=0,
        selected_dimensions=selected_dimensions,
    )
    if not matrix_comparison["all_finite"]:
        raise ValueError("loaded FP16 lens contains NaN/Inf")

    generator = torch.Generator(device="cpu").manual_seed(0)
    residuals = torch.randn(4, lens.d_model, generator=generator)
    reference_outputs = residuals @ reference.T
    loaded_outputs = residuals @ loaded.T
    residual_vector_metrics = {
        str(index): compare_vector_rows(loaded_outputs[index], reference_outputs[index])
        for index in range(residuals.shape[0])
    }

    bad = copy.deepcopy(expected)
    bad["model_config_sha256"] = "0" * 64
    mismatch_detected = False
    try:
        JacobianLens.load(str(lens_path), expected_provenance=bad)
    except ValueError:
        mismatch_detected = True
    if not mismatch_detected:
        raise ValueError("wrong same-width model provenance was not rejected")

    return {
        "independent_process": True,
        "shape": list(loaded.shape),
        "dtype_after_load": str(loaded.dtype),
        "metadata_preserved": lens.provenance == expected,
        "matrix_round_trip": matrix_comparison,
        "fixed_residual_vector_metrics": residual_vector_metrics,
        "wrong_model_provenance_rejected": mismatch_detected,
    }


def main() -> int:
    args = _parse_args()
    result = validate_load(args.lens_path, args.fp32_path, args.manifest_path)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
