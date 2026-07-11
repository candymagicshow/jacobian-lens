"""Reapply the preregistered decision gates to a completed relation-readout run."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from experiments.evaluate_relation_readout import _classify
from experiments.multiprompt_utils import file_sha256
from experiments.smoke_qwen4b import _git_state, _write_manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("artifacts/manifests/qwen3_4b_relation_readout.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    path = args.manifest_path.expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "passed":
        raise ValueError("cannot finalize a failed relation-readout manifest")
    old_decision = manifest["go_no_go"]
    log_path = Path(manifest["outputs"]["log"])
    log_events = (
        [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
        ]
        if log_path.exists()
        else []
    )
    run_complete = next(
        (
            event
            for event in log_events
            if event.get("event") == "relation_readout_complete"
        ),
        None,
    )
    original_classification = (
        run_complete["classification"]
        if run_complete is not None
        else manifest.get("posthoc_decision_review", {}).get(
            "original_classification", old_decision["classification"]
        )
    )
    new_decision = _classify(
        manifest["paired_bootstrap"],
        manifest["relation_margin_vs_zero"],
        manifest["input_control_diagnostics"],
        manifest["shard_sensitivity"],
        manifest["suffix_independence"],
    )
    manifest["go_no_go"] = new_decision
    manifest["posthoc_decision_review"] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "original_classification": original_classification,
        "previous_classification": old_decision["classification"],
        "classification": new_decision["classification"],
        "reason": (
            "The first automatic rule treated overall same-A accuracy above chance "
            "as sufficient and did not make reversal/A-or-B confounds terminal. The "
            "reviewed rule applies the frozen request literally: both verb and adjective "
            "confusable families must switch, B-only must not explain the main score, "
            "and asymmetric reversal must differ directionally from antonym reversal."
        ),
        "metrics_recomputed": False,
        "data_alias_position_or_seed_changes": False,
        "jsonl_sha256_verified": (
            file_sha256(Path(manifest["outputs"]["jsonl"]))
            == manifest["outputs"]["jsonl_sha256"]
        ),
        "summary_csv_sha256_verified": (
            file_sha256(Path(manifest["outputs"]["summary_csv"]))
            == manifest["outputs"]["summary_csv_sha256"]
        ),
    }
    if not manifest["posthoc_decision_review"]["jsonl_sha256_verified"]:
        raise ValueError("raw JSONL hash mismatch")
    if not manifest["posthoc_decision_review"]["summary_csv_sha256_verified"]:
        raise ValueError("summary CSV hash mismatch")
    _write_manifest(path, manifest)
    event = {
        "event": "relation_readout_decision_reviewed",
        "created_at_utc": manifest["posthoc_decision_review"]["created_at_utc"],
        "original_classification": original_classification,
        "previous_classification": old_decision["classification"],
        "classification": new_decision["classification"],
        "metrics_recomputed": False,
    }
    existing = []
    if log_path.exists():
        existing = [
            line
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("event") != "relation_readout_decision_reviewed"
        ]
    existing.append(json.dumps(event, ensure_ascii=False))
    log_path.write_text("\n".join(existing) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "previous": old_decision["classification"],
                "classification": new_decision["classification"],
                "checks": new_decision["checks"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
