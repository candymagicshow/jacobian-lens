"""Add convergence diagnostics and a reproducible go/no-go decision to F5 output."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.semantic_eval_utils import spearman_correlation
from experiments.smoke_qwen4b import _git_state, _write_manifest

CUMULATIVE_IDS = ("semantic-25", "semantic-50", "semantic-75", "semantic-100")
SHARD_IDS = tuple(f"semantic-shard-{index:02d}" for index in range(4))
LAYERS = (12, 24, 34)
DESTRUCTIVE_CONTROLS = ("row_permuted", "column_permuted", "matched_random")
MIN_BOOTSTRAP_SAMPLES = 10_000
MIN_CONTROL_SEPARATED_GROUPS = 2
MIN_STABLE_SPEARMAN = 0.95
MIN_STABLE_TOP10_JACCARD = 0.75


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-jsonl",
        type=Path,
        default=Path("artifacts/evaluations/qwen3_4b_semantic_results.jsonl"),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("artifacts/manifests/qwen3_4b_semantic_evaluation.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("artifacts/evaluations/qwen3_4b_semantic_convergence.csv"),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("artifacts/logs/qwen3_4b_semantic_evaluation.txt"),
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_topk_jaccard(
    left: Sequence[Sequence[int]], right: Sequence[Sequence[int]]
) -> float:
    """Return mean Jaccard for aligned per-item token sets."""
    if len(left) != len(right) or not left:
        raise ValueError("aligned top-k inputs must be non-empty and equal length")
    values = []
    for left_tokens, right_tokens in zip(left, right, strict=True):
        left_set, right_set = set(left_tokens), set(right_tokens)
        values.append(len(left_set & right_set) / max(1, len(left_set | right_set)))
    return float(statistics.mean(values))


def metric_dispersion(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot compute dispersion of empty values")
    return {
        "values": [float(value) for value in values],
        "mean": float(statistics.mean(values)),
        "population_variance": float(statistics.pvariance(values)),
        "population_std": float(statistics.pstdev(values)),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
        "range": float(max(values) - min(values)),
    }


def _load_jacobian_records(path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    expected_ids = set(CUMULATIVE_IDS) | set(SHARD_IDS)
    records: dict[tuple[str, int, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["lens_id"] not in expected_ids or record["variant"] != "jacobian":
                continue
            key = (
                record["lens_id"],
                int(record["source_layer"]),
                record["evaluation_id"],
            )
            if key in records:
                raise ValueError(f"duplicate Jacobian result: {key}")
            records[key] = record
    return records


def _summary_index(
    summaries: Iterable[dict[str, Any]],
) -> dict[tuple[str, int, str, str], dict[str, Any]]:
    return {
        (
            row["lens_id"],
            int(row["source_layer"]),
            row["variant"],
            row["task_group"],
        ): row
        for row in summaries
    }


def _bootstrap_index(
    rows: Iterable[dict[str, Any]],
) -> dict[tuple[str, int, str, str, str], dict[str, Any]]:
    return {
        (
            row["lens_id"],
            int(row["source_layer"]),
            row["task_group"],
            row["baseline"],
            row["metric"],
        ): row
        for row in rows
    }


def build_convergence_diagnostics(
    records: dict[tuple[str, int, str], dict[str, Any]],
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    items = sorted({key[2] for key in records})
    expected_count = (len(CUMULATIVE_IDS) + len(SHARD_IDS)) * len(LAYERS) * len(items)
    if len(items) < 2 or len(records) != expected_count:
        raise ValueError(
            f"incomplete convergence records: got {len(records)}, expected {expected_count}"
        )
    summaries_by_key = _summary_index(summaries)
    cumulative_metrics = []
    for lens_id in CUMULATIVE_IDS:
        for layer in LAYERS:
            row = summaries_by_key[(lens_id, layer, "jacobian", "overall")]
            cumulative_metrics.append(
                {
                    "lens_id": lens_id,
                    "n_prompts": int(lens_id.split("-")[-1]),
                    "source_layer": layer,
                    "mean_reciprocal_rank": row["mean_reciprocal_rank"],
                    "hit_at_10": row["hit_at_10"],
                    "median_target_rank": row["median_target_rank"],
                    "top1_unique_token_ratio": row["top1_unique_token_ratio"],
                    "most_common_top1_fraction": row["most_common_top1_fraction"],
                    "top1_token_entropy_nats": row["top1_token_entropy_nats"],
                    "mean_pairwise_top10_jaccard": row[
                        "mean_pairwise_top10_jaccard"
                    ],
                    "possible_collapse": row["possible_collapse"],
                }
            )

    transitions = []
    pairs = list(zip(CUMULATIVE_IDS, CUMULATIVE_IDS[1:], strict=False)) + [
        (CUMULATIVE_IDS[0], CUMULATIVE_IDS[-1])
    ]
    for left_id, right_id in pairs:
        for layer in LAYERS:
            left_rows = [records[(left_id, layer, item)] for item in items]
            right_rows = [records[(right_id, layer, item)] for item in items]
            left_summary = summaries_by_key[(left_id, layer, "jacobian", "overall")]
            right_summary = summaries_by_key[(right_id, layer, "jacobian", "overall")]
            transitions.append(
                {
                    "from_lens_id": left_id,
                    "to_lens_id": right_id,
                    "source_layer": layer,
                    "target_rank_spearman": spearman_correlation(
                        [row["minimum_target_rank"] for row in left_rows],
                        [row["minimum_target_rank"] for row in right_rows],
                    ),
                    "mean_aligned_top10_jaccard": aligned_topk_jaccard(
                        [row["top_k_token_ids"][:10] for row in left_rows],
                        [row["top_k_token_ids"][:10] for row in right_rows],
                    ),
                    "mean_reciprocal_rank_difference": right_summary[
                        "mean_reciprocal_rank"
                    ]
                    - left_summary["mean_reciprocal_rank"],
                    "hit_at_10_difference": right_summary["hit_at_10"]
                    - left_summary["hit_at_10"],
                    "median_target_rank_difference": right_summary[
                        "median_target_rank"
                    ]
                    - left_summary["median_target_rank"],
                }
            )

    shard_sensitivity = []
    for layer in LAYERS:
        shard_rows = [
            summaries_by_key[(lens_id, layer, "jacobian", "overall")]
            for lens_id in SHARD_IDS
        ]
        shard_sensitivity.append(
            {
                "source_layer": layer,
                "lens_ids": list(SHARD_IDS),
                "mean_reciprocal_rank": metric_dispersion(
                    [row["mean_reciprocal_rank"] for row in shard_rows]
                ),
                "hit_at_10": metric_dispersion(
                    [row["hit_at_10"] for row in shard_rows]
                ),
                "median_target_rank": metric_dispersion(
                    [row["median_target_rank"] for row in shard_rows]
                ),
                "possible_collapse_by_shard": [
                    bool(row["possible_collapse"]) for row in shard_rows
                ],
            }
        )

    group_collapse = [
        {
            "lens_id": row["lens_id"],
            "source_layer": row["source_layer"],
            "task_group": row["task_group"],
            "most_common_top1_fraction": row["most_common_top1_fraction"],
        }
        for row in summaries
        if row["lens_id"] in CUMULATIVE_IDS
        and row["variant"] == "jacobian"
        and row["task_group"] != "overall"
        and row["possible_collapse"]
    ]
    return {
        "evaluation_item_count": len(items),
        "cumulative_metrics": cumulative_metrics,
        "cumulative_transitions": transitions,
        "seventy_five_to_100": [
            row
            for row in transitions
            if row["from_lens_id"] == "semantic-75"
            and row["to_lens_id"] == "semantic-100"
        ],
        "independent_shard_sensitivity": shard_sensitivity,
        "cumulative_group_possible_collapse": group_collapse,
    }


def classify_go_no_go(
    manifest: dict[str, Any], diagnostics: dict[str, Any]
) -> dict[str, Any]:
    summaries = _summary_index(manifest["summary"])
    bootstrap = _bootstrap_index(manifest["paired_bootstrap"])
    task_groups = sorted(
        {
            row["task_group"]
            for row in manifest["summary"]
            if row["task_group"] != "overall"
        }
    )
    bootstrap_sample_counts = {
        int(row["bootstrap_samples"]) for row in manifest["paired_bootstrap"]
    }
    finite = all(
        row["nan_count"] == 0 and row["inf_count"] == 0
        for row in manifest["summary"]
    )
    complete_bootstrap = bootstrap_sample_counts == {MIN_BOOTSTRAP_SAMPLES}

    separated_groups_by_layer: dict[str, list[str]] = {}
    shard_consistency_by_layer: dict[str, bool] = {}
    for layer in LAYERS:
        separated_groups_by_layer[str(layer)] = [
            group
            for group in task_groups
            if all(
                bootstrap[
                    ("semantic-100", layer, group, baseline, "reciprocal_rank")
                ]["ci95_low"]
                > 0
                for baseline in DESTRUCTIVE_CONTROLS
            )
        ]
        shard_consistency_by_layer[str(layer)] = all(
            bootstrap[(shard_id, layer, "overall", baseline, "reciprocal_rank")][
                "ci95_low"
            ]
            > 0
            for shard_id in SHARD_IDS
            for baseline in DESTRUCTIVE_CONTROLS
        )

    stable_75_to_100_by_layer = {
        str(row["source_layer"]): row["target_rank_spearman"]
        >= MIN_STABLE_SPEARMAN
        and row["mean_aligned_top10_jaccard"] >= MIN_STABLE_TOP10_JACCARD
        for row in diagnostics["seventy_five_to_100"]
    }
    no_overall_collapse = all(
        not summaries[("semantic-100", layer, "jacobian", "overall")][
            "possible_collapse"
        ]
        for layer in LAYERS
    )
    no_fixed_top10 = not any(
        value
        for key, value in manifest["fixed_top10_sets_across_all_items"].items()
        if key.startswith("semantic-100:")
    )
    group_collapse_at_100 = [
        row
        for row in diagnostics["cumulative_group_possible_collapse"]
        if row["lens_id"] == "semantic-100"
    ]
    group_collapse_context = []
    for row in group_collapse_at_100:
        layer, group = int(row["source_layer"]), row["task_group"]
        reference_variants = [
            variant
            for variant in ("vanilla_logit_lens", "final_model")
            if summaries[("semantic-100", layer, variant, group)][
                "possible_collapse"
            ]
        ]
        group_collapse_context.append(
            {
                **row,
                "reference_variants_also_flagged": reference_variants,
            }
        )
    evidence_layers = [
        layer
        for layer in LAYERS
        if len(separated_groups_by_layer[str(layer)])
        >= MIN_CONTROL_SEPARATED_GROUPS
        and shard_consistency_by_layer[str(layer)]
        and stable_75_to_100_by_layer[str(layer)]
    ]
    implementation_valid = (
        manifest["status"] == "passed" and finite and complete_bootstrap
    )
    if not implementation_valid or not no_overall_collapse or not no_fixed_top10:
        classification = "NO-GO / IMPLEMENTATION INVESTIGATION"
    elif evidence_layers:
        classification = "GO"
    else:
        classification = "INCONCLUSIVE"
    return {
        "classification": classification,
        "scope": "general non-analogy semantic sanity check only",
        "operational_rule": {
            "minimum_control_separated_task_groups_on_one_layer": MIN_CONTROL_SEPARATED_GROUPS,
            "control_separation_definition": (
                "100-prompt paired MRR CI lower bound > 0 against each of row-, "
                "column-permuted, and Frobenius-matched-random controls"
            ),
            "independent_shard_consistency_definition": (
                "all four 25-prompt shards have overall paired MRR CI lower bound > 0 "
                "against all three destructive controls"
            ),
            "minimum_75_to_100_target_rank_spearman": MIN_STABLE_SPEARMAN,
            "minimum_75_to_100_aligned_top10_jaccard": MIN_STABLE_TOP10_JACCARD,
            "collapse_gate": (
                "no overall >25% top-1 concentration and no fixed top-10 set at 100 prompts"
            ),
        },
        "checks": {
            "evaluation_status_passed": manifest["status"] == "passed",
            "all_summary_logits_finite": finite,
            "bootstrap_sample_counts": sorted(bootstrap_sample_counts),
            "bootstrap_sample_requirement_met": complete_bootstrap,
            "control_separated_task_groups_by_layer": separated_groups_by_layer,
            "independent_shard_consistency_by_layer": shard_consistency_by_layer,
            "stable_75_to_100_by_layer": stable_75_to_100_by_layer,
            "no_100_prompt_overall_collapse": no_overall_collapse,
            "no_100_prompt_fixed_top10_set": no_fixed_top10,
            "100_prompt_possible_group_collapse": group_collapse_context,
            "group_collapse_note": (
                "The frozen >25% rule marks these as possible collapse. It is not an "
                "automatic failure; every flagged group is retained and compared with "
                "vanilla/final-reference concentration."
            ),
            "go_evidence_layers": evidence_layers,
        },
        "interpretation": (
            "The decision is a gate for whether the generic semantic readout path is "
            "credible enough for a later, separately designed pilot. It is not evidence "
            "for any analogy or intervention hypothesis."
        ),
    }


def _write_convergence_csv(path: Path, diagnostics: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for row in diagnostics["cumulative_metrics"]:
        rows.append({"record_type": "cumulative_metric", **row})
    for row in diagnostics["cumulative_transitions"]:
        rows.append({"record_type": "cumulative_transition", **row})
    for row in diagnostics["independent_shard_sensitivity"]:
        for metric in ("mean_reciprocal_rank", "hit_at_10", "median_target_rank"):
            values = row[metric]
            rows.append(
                {
                    "record_type": "shard_sensitivity",
                    "source_layer": row["source_layer"],
                    "metric": metric,
                    "values": json.dumps(values["values"]),
                    "mean": values["mean"],
                    "population_variance": values["population_variance"],
                    "population_std": values["population_std"],
                    "minimum": values["minimum"],
                    "maximum": values["maximum"],
                    "range": values["range"],
                }
            )
    fieldnames = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parse_args()
    results_path = args.results_jsonl.expanduser().resolve()
    manifest_path = args.manifest_path.expanduser().resolve()
    output_csv = args.output_csv.expanduser().resolve()
    log_path = args.log_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "passed":
        raise ValueError("semantic evaluation manifest is not passed")
    if manifest.get("record_count") != 147_420:
        raise ValueError("unexpected semantic evaluation record count")
    records = _load_jacobian_records(results_path)
    diagnostics = build_convergence_diagnostics(records, manifest["summary"])
    decision = classify_go_no_go(manifest, diagnostics)
    _write_convergence_csv(output_csv, diagnostics)
    manifest["schema_version"] = max(2, int(manifest.get("schema_version", 1)))
    manifest["posthoc_convergence_analysis"] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "results_jsonl_sha256": _sha256_file(results_path),
        "analysis_script": str(Path(__file__).resolve()),
        "output_csv": str(output_csv),
        "output_csv_sha256": _sha256_file(output_csv),
        "threshold_note": (
            "Operational stability thresholds are generic concordance gates; no targets, "
            "positions, metrics, control seeds, or model outputs were changed."
        ),
    }
    manifest["convergence_diagnostics"] = diagnostics
    manifest["go_no_go"] = decision
    manifest["outputs"]["convergence_csv"] = str(output_csv)
    _write_manifest(manifest_path, manifest)
    event = {
        "event": "semantic_convergence_complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "classification": decision["classification"],
        "go_evidence_layers": decision["checks"]["go_evidence_layers"],
        "results_jsonl_sha256": manifest["posthoc_convergence_analysis"][
            "results_jsonl_sha256"
        ],
    }
    existing_events = []
    if log_path.exists():
        existing_events = [
            line
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("event") != "semantic_convergence_complete"
        ]
    existing_events.append(json.dumps(event, ensure_ascii=False))
    log_path.write_text("\n".join(existing_events) + "\n", encoding="utf-8")
    print(json.dumps(event, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
