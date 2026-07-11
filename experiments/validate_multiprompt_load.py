"""Independent-process validation for the five-prompt FP16 lens."""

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
from experiments.validate_single_jacobian_load import load_experiment_lens


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens-path", type=Path, required=True)
    parser.add_argument("--fp32-reference-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    return parser.parse_args()


def _mismatch_rejected(
    lens_path: Path,
    expected: dict[str, Any],
    field: str,
    wrong_value: Any,
) -> bool:
    bad = copy.deepcopy(expected)
    bad[field] = wrong_value
    try:
        load_experiment_lens(lens_path, expected_provenance=bad)
    except ValueError:
        return True
    return False


def validate_multiprompt_load(
    lens_path: Path, fp32_reference_path: Path, manifest_path: Path
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["provenance"]
    lens = load_experiment_lens(lens_path, expected_provenance=expected)
    reference_artifact = torch.load(
        fp32_reference_path, map_location="cpu", weights_only=True
    )
    if reference_artifact["provenance"] != expected:
        raise ValueError("FP32 reference provenance differs from manifest")
    if lens.source_layers != expected["source_layers"]:
        raise ValueError("loaded source layers differ from provenance")
    if lens.n_prompts != 5 or reference_artifact["n_prompts"] != 5:
        raise ValueError("loaded lens does not contain five prompts")
    if expected["target_layer"] != 35:
        raise ValueError("manifest target layer is not 35")

    matrix_metrics: dict[str, Any] = {}
    residual_metrics: dict[str, Any] = {}
    generator = torch.Generator(device="cpu").manual_seed(0)
    residuals = torch.randn(4, lens.d_model, generator=generator)
    for layer in lens.source_layers:
        loaded = lens.jacobians[layer]
        reference = reference_artifact["jacobians"][layer].float()
        comparison = compare_full_matrices(
            reference,
            loaded,
            sample_rows=32,
            seed=0,
            selected_dimensions=[
                dimension
                for dimension in SELECTED_DIMENSIONS
                if dimension < lens.d_model
            ],
        )
        if not comparison["all_finite"]:
            raise ValueError(f"loaded L{layer} contains NaN/Inf")
        matrix_metrics[str(layer)] = comparison
        expected_outputs = residuals @ reference.T
        loaded_outputs = residuals @ loaded.T
        residual_metrics[str(layer)] = {
            str(index): compare_vector_rows(
                loaded_outputs[index], expected_outputs[index]
            )
            for index in range(residuals.shape[0])
        }

    mismatch_values = {
        "model_files_sha256": "0" * 64,
        "tokenizer_sha256": "0" * 64,
        "corpus_sha256": "0" * 64,
        "source_layers": [12, 34],
        "target_layer": 34,
        "dim_batch": 2,
        "target_reduction": "mean",
    }
    mismatch_rejections = {
        field: _mismatch_rejected(lens_path, expected, field, wrong_value)
        for field, wrong_value in mismatch_values.items()
    }
    if not all(mismatch_rejections.values()):
        raise ValueError("one or more provenance mismatches were not rejected")
    missing_expected_rejected = False
    try:
        load_experiment_lens(lens_path, expected_provenance=None)
    except ValueError:
        missing_expected_rejected = True
    if not missing_expected_rejected:
        raise ValueError("experiment loader accepted missing provenance")

    return {
        "independent_process": True,
        "source_layers": lens.source_layers,
        "target_layer": expected["target_layer"],
        "n_prompts": lens.n_prompts,
        "d_model": lens.d_model,
        "metadata_preserved": lens.provenance == expected,
        "model_files_sha256": expected["model_files_sha256"],
        "tokenizer_sha256": expected["tokenizer_sha256"],
        "corpus_sha256": expected["corpus_sha256"],
        "matrix_round_trip": matrix_metrics,
        "fixed_residual_vector_transport": residual_metrics,
        "provenance_mismatch_rejections": mismatch_rejections,
        "missing_expected_provenance_rejected": missing_expected_rejected,
    }


def main() -> int:
    args = _parse_args()
    result = validate_multiprompt_load(
        args.lens_path, args.fp32_reference_path, args.manifest_path
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
