"""Freeze the non-analogy Qwen3-4B semantic evaluation protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.multiprompt_utils import file_sha256
from experiments.semantic_eval_utils import (
    CONTROL_SEEDS,
    alias_token_policy,
    sha256_json,
)
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    _load_tokenizer,
    _model_fingerprints,
    _resolve_model_path,
)

EVALUATION_FILES = [
    "lens-eval-association.json",
    "lens-eval-multihop.json",
    "lens-eval-multilingual.json",
    "lens-eval-order-ops.json",
    "lens-eval-poetry.json",
    "lens-eval-typo.json",
]
ORDER_ALIASES = {
    "3": ["3", "three"],
    "4": ["4", "four"],
    "5": ["5", "five"],
    "6": ["6", "six"],
    "7": ["7", "seven"],
    "8": ["8", "eight"],
    "9": ["9", "nine"],
    "10": ["10", "ten"],
    "11": ["11", "eleven"],
    "12": ["12", "twelve"],
    "13": ["13", "thirteen"],
    "15": ["15", "fifteen"],
    "16": ["16", "sixteen"],
    "20": ["20", "twenty"],
    "24": ["24", "twenty-four", "twenty four"],
    "addition": ["+", "addition", "add", "plus"],
    "subtraction": ["-", "subtraction", "subtract", "minus"],
    "multiplication": ["*", "×", "multiplication", "multiply", "times"],
    "division": ["/", "÷", "division", "divide"],
    "mod": ["%", "mod", "modulo", "remainder"],
    "squared": ["²", "squared", "square"],
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument("--evaluation-dir", type=Path, default=Path("data/evaluations"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/evaluations/qwen3_4b_semantic_sanity.json"),
    )
    return parser.parse_args()


def _source_position(group: str, fragments: list[str]) -> int:
    if group == "poetry":
        newline_positions = [
            index for index, fragment in enumerate(fragments) if "\n" in fragment
        ]
        if not newline_positions:
            raise ValueError("poetry prompt has no newline token")
        return newline_positions[-1]
    return len(fragments) - 1


def _aliases(group: str, intermediate: str) -> list[str]:
    if group == "order-ops":
        if intermediate not in ORDER_ALIASES:
            raise ValueError(f"missing frozen order-ops aliases for {intermediate}")
        return ORDER_ALIASES[intermediate]
    return [intermediate]


def freeze_protocol(
    model_path: Path, evaluation_dir: Path, output_path: Path
) -> dict[str, Any]:
    tokenizer = _load_tokenizer(model_path, force_bos=False)
    fingerprints = _model_fingerprints(model_path)
    items: list[dict[str, Any]] = []
    source_assets: list[dict[str, Any]] = []
    for filename in EVALUATION_FILES:
        path = evaluation_dir / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        group = filename.removeprefix("lens-eval-").removesuffix(".json")
        source_assets.append(
            {
                "path": str(path.resolve()),
                "sha256": file_sha256(path),
                "source_item_count": len(payload["items"]),
                "task_group": group,
            }
        )
        for source_index, source_item in enumerate(payload["items"]):
            prompt = source_item["prompt"]
            token_ids = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).input_ids[0].tolist()
            fragments = [
                tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for token_id in token_ids
            ]
            position = _source_position(group, fragments)
            for target_index, intermediate in enumerate(source_item["intermediates"]):
                aliases = _aliases(group, intermediate)
                token_policy = alias_token_policy(tokenizer, aliases)
                accepted = token_policy["accepted_token_ids"]
                evaluation_id = (
                    f"{group}/{source_item['name']}/target-{target_index:02d}"
                )
                items.append(
                    {
                        "evaluation_id": evaluation_id,
                        "source_item_name": source_item["name"],
                        "source_item_index": source_index,
                        "atomic_target_index": target_index,
                        "raw_prompt": prompt,
                        "raw_prompt_sha256": hashlib.sha256(
                            prompt.encode("utf-8")
                        ).hexdigest(),
                        "token_ids": token_ids,
                        "decoded_fragments": fragments,
                        "source_position": position,
                        "source_token_id": token_ids[position],
                        "source_token_fragment": fragments[position],
                        "next_token_interpretation": (
                            "read residual after source token; logits predict the token "
                            "immediately following that position"
                        ),
                        "target_concept": intermediate,
                        "target_aliases": aliases,
                        "alias_tokenization": token_policy["candidates"],
                        "accepted_token_ids": accepted,
                        "multi_token_alias_forms": token_policy[
                            "multi_token_forms"
                        ],
                        "distractor_aliases": [],
                        "distractor_token_ids": [],
                        "task_group": group,
                        "protocol_source": str(path.resolve()),
                        "primary_eligible": bool(accepted),
                        "exclusion_reason": (
                            None
                            if accepted
                            else "all frozen raw/leading-space aliases are multi-token"
                        ),
                    }
                )

    group_total = Counter(item["task_group"] for item in items)
    group_eligible = Counter(
        item["task_group"] for item in items if item["primary_eligible"]
    )
    coverage = {
        "atomic_evaluation_items": len(items),
        "primary_metric_items": sum(item["primary_eligible"] for item in items),
        "excluded_multi_token_only_items": sum(
            not item["primary_eligible"] for item in items
        ),
        "by_task_group": {
            group: {
                "total": group_total[group],
                "primary": group_eligible[group],
                "coverage": group_eligible[group] / group_total[group],
            }
            for group in sorted(group_total)
        },
    }
    metric_definitions = {
        "rank": "one-based full-vocabulary rank; ties break by ascending token ID",
        "multi_alias": "minimum rank over the frozen accepted single-token IDs",
        "hits": [1, 5, 10, 50],
        "readout": "one frozen source position per atomic target and source layer",
        "macro_average": "each eligible atomic evaluation item has equal weight",
        "top_k": 50,
        "collapse_threshold": 0.25,
        "bootstrap_samples": 10_000,
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "model_id_or_path": str(model_path),
        "model_files_sha256": fingerprints["model"]["sha256"],
        "tokenizer_sha256": fingerprints["tokenizer"]["sha256"],
        "force_bos": False,
        "source_layers": [12, 24, 34],
        "source_assets": source_assets,
        "coverage": coverage,
        "control_seeds": CONTROL_SEEDS,
        "metric_definitions": metric_definitions,
        "protocol_audit": {
            "repository_implemented": [
                "JacobianLens.apply/transport",
                "vanilla logit lens via use_jacobian=False",
                "final-model unembedding",
                "full-vocabulary token ranks in jlens.vis._ranks_of",
            ],
            "readme_only_no_executable_evaluator": [
                "six data/evaluations task protocols",
                "workspace-band pass@k definitions",
                "order-ops synonym expansion",
            ],
            "new_in_this_evaluator": [
                "single-token alias coverage",
                "per-layer ranks/top-k JSONL",
                "row/column permutation and matched-random controls",
                "collapse diagnostics",
                "paired deterministic bootstrap",
            ],
            "analogy_evaluations_found": [],
            "excluded_assets": [
                {
                    "path": "data/experiments/*.json",
                    "reason": (
                        "intervention/steering/swap or research-experiment assets; "
                        "outside the non-interventional semantic sanity protocol"
                    ),
                },
                {
                    "path": "walkthrough.ipynb Qwen3.5 gloss/example assets",
                    "reason": "model/tokenizer mismatch and illustrative, not frozen eval",
                },
            ],
        },
        "items": items,
    }
    manifest["protocol_sha256"] = sha256_json(
        {
            "items": items,
            "control_seeds": CONTROL_SEEDS,
            "metric_definitions": metric_definitions,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    args = _parse_args()
    model_path = _resolve_model_path(args.model_path)
    manifest = freeze_protocol(
        model_path,
        args.evaluation_dir.expanduser().resolve(),
        args.output_path.expanduser().resolve(),
    )
    print(json.dumps(manifest["coverage"], ensure_ascii=False, indent=2))
    print(json.dumps({"protocol_sha256": manifest["protocol_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
