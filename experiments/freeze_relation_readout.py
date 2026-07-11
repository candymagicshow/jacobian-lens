"""Freeze the controlled Qwen3 relation-readout benchmark before model evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.relation_readout_utils import (
    RELATION_IDS,
    build_alias_manifest,
    build_prompt_manifest,
    build_relation_items,
    validate_frozen_relation_data,
    validate_no_overlap,
)
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    _fingerprint_files,
    _load_tokenizer,
    _resolve_model_path,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/analogy"))
    parser.add_argument(
        "--fit-corpus",
        type=Path,
        default=Path("data/baseline/wikitext_100_equal_length_prompts.json"),
    )
    parser.add_argument(
        "--semantic-evaluation",
        type=Path,
        default=Path("data/evaluations/qwen3_4b_semantic_sanity.json"),
    )
    return parser.parse_args()


def _tokenizer_fingerprint(model_path: Path) -> dict[str, Any]:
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
    return _fingerprint_files(model_path, tokenizer_files)


def _reference_records(fit_path: Path, evaluation_path: Path) -> list[dict[str, Any]]:
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    records = [
        {"raw": item["raw_text"], "token_ids": item["token_ids"]}
        for item in fit["prompts"]
    ]
    records.extend(
        {"raw": item["raw_prompt"], "token_ids": item["token_ids"]}
        for item in evaluation["items"]
    )
    return records


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_review(path: Path, benchmark: dict[str, Any]) -> None:
    lines = [
        "# Controlled relation-readout pilot review",
        "",
        "This table is frozen before any model or lens output is inspected.",
        "",
        "| ID | Relation | Direction | A | B | C | D | Mismatch B | Same-A flips |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in benchmark["items"]:
        flips = ", ".join(
            f"{flip['relation_id']}:{flip['B']}"
            for flip in item["same_a_relation_flips"]
        ) or "—"
        mismatch = item["mismatched_pair_control"]
        lines.append(
            "| {item_id} | {relation_id} | {directionality} | {A} | {B} | {C} | "
            "{D} | {mismatch_relation}:{mismatch_b} | {flips} |".format(
                **item,
                mismatch_relation=mismatch["relation_id"],
                mismatch_b=mismatch["B"],
                flips=flips,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = _parse_args()
    model_path = _resolve_model_path(args.model_path)
    output_dir = args.output_dir.expanduser().resolve()
    tokenizer = _load_tokenizer(model_path, force_bos=False)
    fingerprint = _tokenizer_fingerprint(model_path)
    benchmark = build_relation_items(tokenizer)
    aliases = build_alias_manifest(tokenizer, fingerprint["sha256"])
    prompts = build_prompt_manifest(
        tokenizer,
        fingerprint["sha256"],
        benchmark,
    )
    validation = validate_frozen_relation_data(
        benchmark,
        aliases,
        prompts,
        tokenizer=tokenizer,
    )
    overlap = validate_no_overlap(
        prompts["prompts"],
        _reference_records(
            args.fit_corpus.expanduser().resolve(),
            args.semantic_evaluation.expanduser().resolve(),
        ),
    )
    benchmark["tokenizer"] = {
        "model_path": str(model_path),
        **fingerprint,
    }
    benchmark["pre_run_static_validation"] = {
        **validation,
        "overlap": overlap,
        "model_or_lens_output_read": False,
    }
    # The added provenance is deliberately outside the frozen definition hash.
    _write_json(output_dir / "relation_readout_pilot.json", benchmark)
    _write_json(output_dir / "relation_aliases_qwen3.json", aliases)
    _write_json(output_dir / "relation_readout_prompts_qwen3.json", prompts)
    _write_review(output_dir / "relation_readout_pilot_review.md", benchmark)
    print(
        json.dumps(
            {
                "status": "passed",
                "relations": list(RELATION_IDS),
                "items": benchmark["item_count"],
                "prompts": prompts["prompt_count"],
                "alias_coverage": validation["alias_coverage"],
                "overlap": overlap,
                "output_dir": str(output_dir),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
