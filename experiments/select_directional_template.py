"""Select a full-analogy template using behavior only, then freeze eval inputs."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from experiments.compute_single_jacobian import _load_model
from experiments.directional_diagnostic_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    DIRECTIONAL_FAMILIES,
    FAMILIES,
    LAYERS,
    POSITIONS,
    PROBE_SEEDS,
    RIDGE_ALPHA_GRID,
    render_directional_prompt,
    sha256_json,
    validate_directional_candidates,
    write_json,
)
from experiments.semantic_eval_utils import CONTROL_SEEDS, token_rank
from experiments.smoke_qwen4b import MODEL_PATH_ENV, _resolve_model_path
from jlens.hooks import ActivationRecorder


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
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
        "--output-dir", type=Path, default=Path("data/analogy/directional")
    )
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _behavior_records(model: Any, prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for prompt in prompts:
        grouped[(prompt["template_id"], len(prompt["token_ids"]))].append(prompt)
    for _, group in sorted(grouped.items()):
        for start in range(0, len(group), 16):
            chunk = group[start : start + 16]
            input_ids = torch.tensor(
                [prompt["token_ids"] for prompt in chunk], device=model.input_device
            )
            with ActivationRecorder(model.layers, at=[35]) as recorder, torch.no_grad():
                model.forward(input_ids)
            residuals = torch.stack(
                [
                    recorder.activations[35][index, prompt["role_positions"]["P_apply"]]
                    for index, prompt in enumerate(chunk)
                ]
            )
            logits = model.unembed(residuals).float()
            top_ids = logits.argmax(dim=-1)
            for index, prompt in enumerate(chunk):
                answer_id = int(prompt["answer_token_id"])
                rank = token_rank(logits[index], answer_id)
                output.append(
                    {
                        "prompt_id": prompt["prompt_id"],
                        "item_id": prompt["item_id"],
                        "split": prompt["split"],
                        "template_id": prompt["template_id"],
                        "family": prompt["family"],
                        "direction": prompt["direction"],
                        "answer_token_id": answer_id,
                        "top1_token_id": int(top_ids[index]),
                        "exact_next_token_correct": int(top_ids[index]) == answer_id,
                        "answer_rank": rank,
                        "answer_reciprocal_rank": 1.0 / rank,
                    }
                )
    return output


def _aggregate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record["split"], record["template_id"], "overall")].append(record)
        groups[(record["split"], record["template_id"], f"family:{record['family']}")].append(record)
        groups[(record["split"], record["template_id"], f"direction:{record['direction']}")].append(record)
    return [
        {
            "split": split,
            "template_id": template_id,
            "group": group,
            "n": len(values),
            "exact_next_token_accuracy": sum(
                record["exact_next_token_correct"] for record in values
            )
            / len(values),
            "answer_mrr": sum(record["answer_reciprocal_rank"] for record in values)
            / len(values),
        }
        for (split, template_id, group), values in sorted(groups.items())
    ]


def _factorial_prompts(
    model: Any,
    items: list[dict[str, Any]],
    primary_template: str,
) -> list[dict[str, Any]]:
    output = []
    for item in items:
        alternate = next(
            candidate
            for candidate in items
            if candidate["family"] == item["family"]
            and candidate["fold_id"] == item["fold_id"]
            and candidate["direction"] == item["direction"]
            and candidate["receiver_lexeme_family"] == item["receiver_lexeme_family"]
            and candidate["source_lexeme_family"] != item["source_lexeme_family"]
        )
        variants = {
            "AB": {},
            "AB_prime": {"B": alternate["B"]},
            "A_prime_B": {"A": alternate["A"]},
            "A_prime_B_prime": {"A": alternate["A"], "B": alternate["B"]},
        }
        rendered = {
            variant: render_directional_prompt(
                model.tokenizer,
                item,
                primary_template,
                replacements=replacements,
            )
            for variant, replacements in variants.items()
        }
        reference = rendered["AB"]
        for variant, prompt in rendered.items():
            if len(prompt["token_ids"]) != len(reference["token_ids"]):
                raise ValueError(f"factorial length mismatch: {item['item_id']} {variant}")
            if prompt["role_positions"] != reference["role_positions"]:
                raise ValueError(f"factorial position mismatch: {item['item_id']} {variant}")
            output.append(
                {
                    "factorial_id": f"{item['item_id']}-{variant}",
                    "item_id": item["item_id"],
                    "variant": variant,
                    "alternate_item_id": alternate["item_id"],
                    "same_sequence_length": True,
                    "same_role_positions": True,
                    "same_attention_kernel_shape": True,
                    "prompt": prompt,
                }
            )
    return output


def _probe_config(
    primary_template: str | None, secondary_templates: list[str]
) -> dict[str, Any]:
    family_classes = list(FAMILIES)
    joint_classes = [
        f"{family}:{direction}"
        for family in DIRECTIONAL_FAMILIES
        for direction in ("forward", "reverse")
    ] + ["antonym:symmetric"]
    config = {
        "schema_version": 1,
        "research_question": (
            "whether full-analogy solving forms and reuses a direction-sensitive, "
            "role-bound relation representation"
        ),
        "representations_are_equal_status": True,
        "probe_success_is_not_causal_evidence": True,
        "primary_template": primary_template,
        "secondary_templates": secondary_templates,
        "activation_status": (
            "activated" if primary_template is not None else "not_activated"
        ),
        "primary_layer": 34,
        "primary_positions": ["P_source", "P_bridge"],
        "secondary_layers": [12, 24],
        "secondary_positions": ["P_receiver", "P_apply"],
        "all_layers": list(LAYERS),
        "all_positions": list(POSITIONS),
        "representations": [
            "raw_residual",
            "j_space",
            "vanilla_logits",
            "final_logits",
            "ordered_ab_embeddings",
            "unordered_ab_embedding",
            "b_only_embedding",
            "position_template_metadata",
            "matched_random_projection",
        ],
        "class_order": {
            "family": family_classes,
            "conditional_direction": ["forward", "reverse"],
            "joint": joint_classes,
            "antonym_direction_treatment": "symmetric control excluded from conditional direction",
        },
        "classifier": "multiclass ridge least-squares linear classifier",
        "normalization": "feature mean/std learned only from outer-training data",
        "regularization_grid": list(RIDGE_ALPHA_GRID),
        "seeds": list(PROBE_SEEDS),
        "outer_split": (
            "four leave-lexeme-family-out folds; orientation pairs, source lexemes, "
            "and receiver lexemes stay within one fold"
        ),
        "nested_validation": (
            "for outer fold k, validation fold is (k+1) mod 4 and remaining two "
            "folds are fit data; refit on all three outer-training folds"
        ),
        "held_out_template": "train on two active templates and test the third",
        "cross_position_transfer": [
            ["P_bridge", "P_receiver"],
            ["P_bridge", "P_apply"],
            ["P_source", "P_bridge"],
            ["P_apply", "P_bridge"],
        ],
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "matrix_control_seeds": CONTROL_SEEDS,
        "factorial_interaction": (
            "score(AB)-score(AB')-score(A'B)+score(A'B') using matched-length "
            "prompts and the frozen primary-template direction decoder"
        ),
    }
    config["definition_sha256"] = sha256_json(config)
    return config


def main() -> int:
    args = _parse_args()
    started = time.perf_counter()
    model_path = _resolve_model_path(args.model_path)
    benchmark = _load(args.candidates.expanduser().resolve())
    candidates = _load(args.candidate_prompts.expanduser().resolve())
    _, model, model_metadata = _load_model(model_path)
    validation = validate_directional_candidates(benchmark, candidates, model.tokenizer)
    dev_prompts = [prompt for prompt in candidates["prompts"] if prompt["split"] == "development"]
    dev_records = _behavior_records(model, dev_prompts)
    dev_aggregate = _aggregate(dev_records)
    dev_overall = {
        row["template_id"]: row["exact_next_token_accuracy"]
        for row in dev_aggregate
        if row["group"] == "overall"
    }
    eligible = [
        template_id
        for template_id, accuracy in dev_overall.items()
        if accuracy >= candidates["template_selection_policy"]["minimum_accuracy"]
    ]
    best_candidate = min(
        dev_overall,
        key=lambda template_id: (-dev_overall[template_id], template_id),
    )
    selected = (
        min(eligible, key=lambda template_id: (-dev_overall[template_id], template_id))
        if eligible
        else None
    )
    evaluation_candidate = selected or best_candidate
    eval_prompts = [
        prompt
        for prompt in candidates["prompts"]
        if prompt["split"] == "evaluation"
        and prompt["template_id"] == evaluation_candidate
    ]
    eval_records = _behavior_records(model, eval_prompts)
    all_records = [*dev_records, *eval_records]
    aggregate = _aggregate(all_records)
    eval_accuracy = next(
        row["exact_next_token_accuracy"]
        for row in aggregate
        if row["split"] == "evaluation"
        and row["template_id"] == evaluation_candidate
        and row["group"] == "overall"
    )
    gate_passed = (
        selected is not None
        and dev_overall[selected] >= 0.8
        and eval_accuracy >= 0.8
    )
    secondary_order = candidates["template_selection_policy"][
        "secondary_template_order"
    ]
    secondary = [template_id for template_id in secondary_order if template_id != selected][:2]
    output_dir = args.output_dir.expanduser().resolve()
    behavior = {
        "schema_version": 1,
        "status": "passed" if gate_passed else "behavior_gate_failed",
        "candidate_definition_sha256": candidates["definition_sha256"],
        "selection_metric": "development exact next-token accuracy",
        "minimum_accuracy": 0.8,
        "best_development_candidate": best_candidate,
        "selected_primary_template": selected,
        "held_out_evaluation_candidate": evaluation_candidate,
        "secondary_templates": secondary,
        "development_accuracy_by_template": dev_overall,
        "evaluation_accuracy": eval_accuracy,
        "gate_passed": gate_passed,
        "records": all_records,
        "aggregate": aggregate,
        "model_metadata": model_metadata,
        "wall_clock_seconds": time.perf_counter() - started,
    }
    behavior["definition_sha256"] = sha256_json(behavior)
    write_json(output_dir / "directional_behavior_selection.json", behavior)
    if not gate_passed:
        print(
            json.dumps(
                {
                    "status": behavior["status"],
                    "best_development_candidate": best_candidate,
                    "selected_primary_template": None,
                    "development_accuracy_by_template": dev_overall,
                    "held_out_evaluation_candidate": evaluation_candidate,
                    "evaluation_accuracy": eval_accuracy,
                    "minimum_accuracy": 0.8,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 2
    evaluation_items = [item for item in benchmark["items"] if item["split"] == "evaluation"]
    active = [selected, *secondary]
    active_prompts = [
        prompt
        for prompt in candidates["prompts"]
        if prompt["split"] == "evaluation" and prompt["template_id"] in active
    ]
    factorial = _factorial_prompts(model, evaluation_items, selected)
    frozen = {
        "schema_version": 1,
        "candidate_benchmark_sha256": benchmark["definition_sha256"],
        "candidate_prompt_sha256": candidates["definition_sha256"],
        "behavior_selection_sha256": behavior["definition_sha256"],
        "primary_template": selected,
        "secondary_templates": secondary,
        "active_templates": active,
        "behavior_gate": {
            "development_accuracy": dev_overall[selected],
            "evaluation_accuracy": eval_accuracy,
            "threshold": 0.8,
            "passed": True,
        },
        "items": evaluation_items,
        "prompts": active_prompts,
        "same_length_factorial_prompts": factorial,
        "receiver_counterbalancing": {
            "receivers_per_source_pair": 2,
            "same_receiver_across_past_and_gerund": True,
            "same_receiver_across_comparative_superlative_antonym": True,
            "source_receiver_pools_disjoint": True,
        },
        "full_analogy_primary_required": True,
    }
    frozen["definition_sha256"] = sha256_json(frozen)
    config = _probe_config(selected, secondary)
    write_json(output_dir / "directional_role_binding_benchmark.json", frozen)
    write_json(output_dir / "directional_probe_config.json", config)
    print(
        json.dumps(
            {
                "status": "passed",
                "validation": validation,
                "selected": selected,
                "best_candidate": best_candidate,
                "development_accuracy": dev_overall[selected],
                "evaluation_accuracy": eval_accuracy,
                "secondary": secondary,
                "evaluation_items": len(evaluation_items),
                "active_prompts": len(active_prompts),
                "factorial_prompts": len(factorial),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
