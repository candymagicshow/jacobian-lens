"""Finalize a directional diagnostic that stopped at its behavior gate."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.directional_diagnostic_utils import sha256_json, write_json
from experiments.multiprompt_utils import file_sha256
from experiments.select_directional_template import _probe_config
from experiments.smoke_qwen4b import _git_state, _write_manifest


def behavior_gate_decision(behavior: dict[str, Any]) -> dict[str, Any]:
    threshold = float(behavior["minimum_accuracy"])
    selected = behavior["selected_primary_template"]
    best_candidate = behavior["best_development_candidate"]
    dev_accuracy = float(
        behavior["development_accuracy_by_template"][best_candidate]
    )
    eval_accuracy = float(behavior["evaluation_accuracy"])
    passed = (
        selected is not None
        and dev_accuracy >= threshold
        and eval_accuracy >= threshold
    )
    return {
        "classification": (
            "PROCEED TO REPRESENTATIONAL DIAGNOSTIC"
            if passed
            else "INCONCLUSIVE — BEHAVIOR PREREQUISITE NOT MET"
        ),
        "behavior_gate_passed": passed,
        "threshold": threshold,
        "best_development_template": best_candidate,
        "selected_primary_template": selected,
        "best_development_accuracy": dev_accuracy,
        "held_out_evaluation_accuracy": eval_accuracy,
        "representation_extraction_authorized": passed,
        "causal_experiment_authorized": False,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--behavior",
        type=Path,
        default=Path(
            "data/analogy/directional/directional_behavior_selection.json"
        ),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("data/analogy/directional/directional_candidates.json"),
    )
    parser.add_argument(
        "--candidate-prompts",
        type=Path,
        default=Path(
            "data/analogy/directional/directional_candidate_prompts.json"
        ),
    )
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        default=Path(
            "data/analogy/directional/directional_role_binding_benchmark.json"
        ),
    )
    parser.add_argument(
        "--probe-config-output",
        type=Path,
        default=Path("data/analogy/directional/directional_probe_config.json"),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path(
            "artifacts/evaluations/qwen3_4b_directional_behavior_summary.csv"
        ),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path(
            "artifacts/manifests/qwen3_4b_directional_role_binding.json"
        ),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("artifacts/logs/qwen3_4b_directional_role_binding.txt"),
    )
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = _parse_args()
    behavior_path = args.behavior.expanduser().resolve()
    candidates_path = args.candidates.expanduser().resolve()
    prompt_path = args.candidate_prompts.expanduser().resolve()
    behavior = _load(behavior_path)
    candidates = _load(candidates_path)
    prompts = _load(prompt_path)
    decision = behavior_gate_decision(behavior)
    if decision["behavior_gate_passed"]:
        raise ValueError("this finalizer is only for a failed behavior gate")

    evaluation_items = [
        item for item in candidates["items"] if item["split"] == "evaluation"
    ]
    benchmark = {
        "schema_version": 1,
        "status": "not_activated_behavior_gate_failed",
        "research_question": candidates["research_question"],
        "candidate_benchmark_sha256": candidates["definition_sha256"],
        "candidate_prompt_sha256": prompts["definition_sha256"],
        "behavior_selection_sha256": behavior["definition_sha256"],
        "primary_template": None,
        "evaluation_items": evaluation_items,
        "active_prompts": [],
        "representation_artifact": None,
        "factorial_controls": None,
        "stop_reason": (
            "No frozen candidate reached 80% development behavior accuracy; the best "
            "candidate also failed the 80% held-out evaluation gate."
        ),
        "full_analogy_candidates_only": True,
        "source_receiver_lexemes_disjoint": True,
        "forward_reverse_source_pair_multisets_matched": True,
    }
    benchmark["definition_sha256"] = sha256_json(benchmark)
    benchmark_output = args.benchmark_output.expanduser().resolve()
    write_json(benchmark_output, benchmark)

    probe_config = _probe_config(None, [])
    probe_config["activation_status"] = "not_activated_behavior_gate_failed"
    probe_config["activation_blocker"] = decision
    probe_config["definition_sha256"] = sha256_json(
        {
            key: value
            for key, value in probe_config.items()
            if key != "definition_sha256"
        }
    )
    probe_output = args.probe_config_output.expanduser().resolve()
    write_json(probe_output, probe_config)

    summary_csv = args.summary_csv.expanduser().resolve()
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = behavior["aggregate"]
    fieldnames = sorted({key for row in rows for key in row})
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = args.manifest_path.expanduser().resolve()
    log_path = args.log_path.expanduser().resolve()
    manifest = {
        "schema_version": 1,
        "status": "stopped_at_behavior_gate",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "decision": decision,
        "interpretation": (
            "The required full-analogy behavior prerequisite failed. No raw residual, "
            "J-space, vanilla-logit, lexical-baseline, matched-random, factorial, probe, "
            "or cross-position result was computed."
        ),
        "research_boundary": (
            "This is inconclusive about directional relation information and does not "
            "support BAG-OF-CONCEPTS, J-SPACE BOTTLENECK, or directional-readout claims."
        ),
        "behavior_selection": behavior,
        "candidate_benchmark_sha256": candidates["definition_sha256"],
        "candidate_prompt_sha256": prompts["definition_sha256"],
        "model_metadata": behavior["model_metadata"],
        "stages": {
            "candidate_freeze": "completed",
            "behavior_development": "completed",
            "held_out_behavior_evaluation": "completed",
            "primary_template_freeze": "not_completed",
            "representation_extraction": "not_run",
            "probe_training": "not_run",
            "factorial_controls": "not_run",
            "bootstrap": "not_run",
            "causal_intervention": "prohibited_and_not_run",
        },
        "outputs": {
            "behavior_selection": str(behavior_path),
            "behavior_selection_sha256": file_sha256(behavior_path),
            "inactive_benchmark": str(benchmark_output),
            "inactive_benchmark_sha256": file_sha256(benchmark_output),
            "inactive_probe_config": str(probe_output),
            "inactive_probe_config_sha256": file_sha256(probe_output),
            "behavior_summary_csv": str(summary_csv),
            "behavior_summary_csv_sha256": file_sha256(summary_csv),
            "manifest": str(manifest_path),
            "log": str(log_path),
        },
    }
    _write_manifest(manifest_path, manifest)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {
                "event": "directional_diagnostic_stopped",
                "classification": decision["classification"],
                "reason": benchmark["stop_reason"],
                "representations_computed": False,
                "causal_interventions_run": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
