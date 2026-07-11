"""Provenance-safe FP32 merge of four semantic Jacobian shard checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from experiments.compute_single_jacobian import RunLog
from experiments.multiprompt_utils import (
    compact_matrix_statistics,
    compare_lenses,
    file_sha256,
    tensor_sha256,
    validate_lens_equivalence,
)
from experiments.semantic_fit_utils import (
    load_semantic_shard_checkpoint,
    merge_semantic_shards,
)
from experiments.single_jacobian_utils import SELECTED_DIMENSIONS
from experiments.smoke_qwen4b import SmokeFailure, _git_state, _write_manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=Path("data/baseline/wikitext_100_equal_length_prompts.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("artifacts/manifests/qwen3_4b_semantic_fit.json"),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("artifacts/logs/qwen3_4b_semantic_fit.txt"),
    )
    return parser.parse_args()


def _common_from_shard(provenance: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "artifact_role",
        "shard_id",
        "shard_prompt_indices",
        "shard_prompt_ids",
    }
    return {key: value for key, value in provenance.items() if key not in excluded}


def main() -> int:
    args = _parse_args()
    started = time.perf_counter()
    output_dir = args.output_dir.expanduser().resolve()
    corpus_path = args.corpus_path.expanduser().resolve()
    manifest_path = args.manifest_path.expanduser().resolve()
    log_path = args.log_path.expanduser().resolve()
    log = RunLog()
    try:
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        shard_manifests: list[dict[str, Any]] = []
        shard_lenses = []
        for shard_id in range(4):
            label = f"{shard_id:02d}"
            shard_manifest_path = (
                output_dir / "manifests" / f"qwen3_4b_semantic_shard_{label}.json"
            )
            shard_manifest = json.loads(
                shard_manifest_path.read_text(encoding="utf-8")
            )
            if shard_manifest.get("status") != "passed":
                raise SmokeFailure(f"semantic shard {label} manifest is not passed")
            checkpoint_path = Path(
                shard_manifest["artifacts"]["fp32_checkpoint"]["path"]
            )
            lens = load_semantic_shard_checkpoint(
                checkpoint_path,
                expected_provenance=shard_manifest["provenance"],
            )
            shard_manifests.append(shard_manifest)
            shard_lenses.append(lens)
        common = _common_from_shard(shard_manifests[0]["provenance"])
        if common["corpus_file_sha256"] != file_sha256(corpus_path):
            raise SmokeFailure("semantic corpus file hash differs from shard provenance")
        if common["corpus_definition_sha256"] != corpus["corpus_definition_sha256"]:
            raise SmokeFailure("semantic corpus definition differs from shard provenance")
        for shard_id, shard_manifest in enumerate(shard_manifests):
            if _common_from_shard(shard_manifest["provenance"]) != common:
                raise SmokeFailure(f"semantic shard {shard_id:02d} common provenance differs")

        lens_dir = output_dir / "lenses"
        lens_dir.mkdir(parents=True, exist_ok=True)
        cumulative: dict[str, Any] = {}
        prefix_lenses = []
        for shard_count in range(1, 5):
            prefix_lenses.append(shard_lenses[shard_count - 1])
            merged = merge_semantic_shards(
                prefix_lenses,
                common_provenance=common,
                corpus=corpus,
                shard_ids=list(range(shard_count)),
            )
            n_prompts = shard_count * 25
            lens_id = f"semantic-{n_prompts}"
            lens_path = lens_dir / f"qwen3_4b_semantic_{n_prompts}_fp16.pt"
            merged.save(str(lens_path), dtype=torch.float16)
            source_shard_comparison = None
            if shard_count == 1:
                source_shard_comparison = compare_lenses(
                    merged,
                    shard_lenses[0],
                    selected_dimensions=SELECTED_DIMENSIONS,
                )
                validate_lens_equivalence(
                    source_shard_comparison,
                    relative_frobenius_limit=1e-6,
                    cosine_minimum=0.999999,
                )
            cumulative[lens_id] = {
                "lens_id": lens_id,
                "n_prompts": merged.n_prompts,
                "source_layers": merged.source_layers,
                "target_layer": common["target_layer"],
                "provenance": merged.provenance,
                "matrix_statistics": {
                    str(layer): compact_matrix_statistics(matrix)
                    for layer, matrix in merged.jacobians.items()
                },
                "matrix_sha256": {
                    str(layer): tensor_sha256(matrix)
                    for layer, matrix in merged.jacobians.items()
                },
                "artifact": {
                    "path": str(lens_path),
                    "size_bytes": lens_path.stat().st_size,
                },
                "source_shard_comparison": source_shard_comparison,
            }
            log.emit(
                "semantic_cumulative_lens_saved",
                lens_id=lens_id,
                n_prompts=merged.n_prompts,
                artifact=cumulative[lens_id]["artifact"],
            )
        summary = {
            "schema_version": 1,
            "status": "passed",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "git": _git_state(),
            "corpus_path": str(corpus_path),
            "corpus_file_sha256": file_sha256(corpus_path),
            "corpus_definition_sha256": corpus["corpus_definition_sha256"],
            "dataset": corpus["dataset"],
            "common_provenance": common,
            "shards": {
                f"semantic-shard-{shard_id:02d}": {
                    "manifest": str(
                        output_dir
                        / "manifests"
                        / f"qwen3_4b_semantic_shard_{shard_id:02d}.json"
                    ),
                    "n_prompts": shard_lenses[shard_id].n_prompts,
                    "provenance": shard_lenses[shard_id].provenance,
                    "resources": shard_manifests[shard_id]["resources"],
                    "matrix_statistics": shard_manifests[shard_id][
                        "matrix_statistics"
                    ],
                }
                for shard_id in range(4)
            },
            "lenses": cumulative,
            "total_wall_clock_seconds": time.perf_counter() - started,
            "manifest_path": str(manifest_path),
            "log_path": str(log_path),
        }
        _write_manifest(manifest_path, summary)
        log.emit(
            "semantic_merge_complete",
            status="passed",
            total_wall_clock_seconds=time.perf_counter() - started,
        )
        return 0
    except Exception as exc:
        log.emit("failure", exception_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        log.write(log_path)


if __name__ == "__main__":
    raise SystemExit(main())
