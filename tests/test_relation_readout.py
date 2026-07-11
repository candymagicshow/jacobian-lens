import copy
import re
from types import SimpleNamespace

import pytest
import torch

from experiments.evaluate_relation_readout import _classify, _summarize_main
from experiments.relation_readout_utils import (
    RELATION_IDS,
    TEMPLATE_IDS,
    build_alias_manifest,
    build_prompt_manifest,
    build_relation_items,
    macro_f1,
    relation_bootstrap,
    render_control_prompt,
    score_relation_logits,
    sha256_json,
    suffix_independence_errors,
    validate_frozen_relation_data,
    validate_no_overlap,
)


class _Tokenizer:
    def __init__(self):
        self._ids = {}

    def _tokenize(self, text):
        matches = list(re.finditer(r"::|[A-Za-z]+|:|,", text))
        values = [match.group(0) for match in matches]
        for value in values:
            self._ids.setdefault(value, len(self._ids) + 1)
        return matches, [self._ids[value] for value in values]

    def __call__(self, text, **kwargs):
        matches, token_ids = self._tokenize(text)
        result = {"input_ids": token_ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = [match.span() for match in matches]
        return SimpleNamespace(**result)

    def decode(self, token_ids, **_kwargs):
        reverse = {token_id: value for value, token_id in self._ids.items()}
        return reverse[token_ids[0]]


@pytest.fixture
def frozen_data():
    tokenizer = _Tokenizer()
    benchmark = build_relation_items(tokenizer)
    aliases = build_alias_manifest(tokenizer, "a" * 64)
    prompts = build_prompt_manifest(tokenizer, "a" * 64, benchmark)
    return tokenizer, benchmark, aliases, prompts


def test_single_token_roles_aliases_balance_and_directionality(frozen_data):
    tokenizer, benchmark, aliases, prompts = frozen_data
    result = validate_frozen_relation_data(
        benchmark, aliases, prompts, tokenizer=tokenizer
    )
    assert result["item_count"] == 144
    assert result["prompt_count"] == 432
    assert result["relation_counts"] == {relation_id: 24 for relation_id in RELATION_IDS}
    assert result["template_counts"] == {template_id: 144 for template_id in TEMPLATE_IDS}
    assert all(result["alias_coverage"][relation_id] >= 1 for relation_id in RELATION_IDS)
    assert benchmark["relations"]["antonym"]["directionality"] == "symmetric"
    assert all(
        benchmark["relations"][relation_id]["directionality"] == "asymmetric"
        for relation_id in RELATION_IDS
        if relation_id != "antonym"
    )


def test_role_positions_come_from_token_ranges(frozen_data):
    _, _, _, prompts = frozen_data
    for prompt in prompts["prompts"]:
        positions = prompt["role_positions"]
        ranges = prompt["token_ranges"]
        assert positions["P_source"] == ranges["B"][1] - 1
        assert positions["P_bridge"] == ranges["bridge"][1] - 1
        assert positions["P_receiver"] == ranges["C"][1] - 1
        assert positions["P_apply"] == len(prompt["token_ids"]) - 1
        assert all(ranges[role][1] - ranges[role][0] == 1 for role in ("A", "B", "C"))


def test_known_six_way_relation_classification_multi_alias_rank_and_margin():
    logits = torch.tensor([0.0, 1.0, 8.4, 3.0, 9.0, 5.0, 4.0, 8.5])
    aliases = {
        "plural": [0],
        "past": [1],
        "gerund": [2, 7],
        "comparative": [3],
        "superlative": [4],
        "antonym": [5],
    }
    result = score_relation_logits(logits, "gerund", aliases, top_k=8)
    assert result["predicted_relation"] == "gerund"
    assert result["six_way_correct"]
    assert result["minimum_relation_rank"] == 2
    assert result["relation_reciprocal_rank"] == 0.5
    assert result["relation_margin"] > 0


def test_macro_f1_and_bootstrap_determinism():
    expected = list(RELATION_IDS)
    assert macro_f1(expected, expected) == 1.0
    first = relation_bootstrap([1.0, 2.0, 3.0], [0.0, 1.0, 1.0], seed_key="x")
    second = relation_bootstrap([1.0, 2.0, 3.0], [0.0, 1.0, 1.0], seed_key="x")
    assert first == second


def test_frozen_hash_mismatch_and_multitoken_role_rejection(frozen_data):
    tokenizer, benchmark, aliases, prompts = frozen_data
    wrong = copy.deepcopy(benchmark)
    wrong["items"][0]["A"] = "changed"
    with pytest.raises(ValueError, match="benchmark definition hash"):
        validate_frozen_relation_data(wrong, aliases, prompts, tokenizer=tokenizer)

    wrong_prompts = copy.deepcopy(prompts)
    wrong_prompts["prompts"][0]["token_ranges"]["A"] = [0, 2]
    prompt = wrong_prompts["prompts"][0]
    prompt["prompt_sha256"] = sha256_json(
        {key: value for key, value in prompt.items() if key != "prompt_sha256"}
    )
    wrong_prompts["definition_sha256"] = sha256_json(
        {
            key: value
            for key, value in wrong_prompts.items()
            if key != "definition_sha256"
        }
    )
    with pytest.raises(ValueError, match="multi-token lexical role"):
        validate_frozen_relation_data(
            benchmark, aliases, wrong_prompts, tokenizer=tokenizer
        )


def test_no_overlap_checks_raw_tokens_and_eight_grams(frozen_data):
    _, _, _, prompts = frozen_data
    prompt = prompts["prompts"][0]
    clean_reference = [{"raw": "unrelated", "token_ids": [999] * 8}]
    result = validate_no_overlap([prompt], clean_reference)
    assert not result["raw_exact_matches"]
    with pytest.raises(ValueError, match="overlap"):
        validate_no_overlap(
            [prompt],
            [{"raw": prompt["raw_prompt"], "token_ids": prompt["token_ids"]}],
        )


def test_control_prompt_generation_and_reversal(frozen_data):
    tokenizer, benchmark, _, _ = frozen_data
    item = benchmark["items"][0]
    source = render_control_prompt(tokenizer, item, "T1", "source_pair")
    reverse = render_control_prompt(tokenizer, item, "T1", "reversed_pair")
    a_only = render_control_prompt(tokenizer, item, "T1", "a_only")
    mismatch = render_control_prompt(
        tokenizer,
        item,
        "T1",
        "mismatched_pair",
        replacement_b="walked",
    )
    assert "cat" in source["raw_prompt"] and "cats" in source["raw_prompt"]
    assert "cats : cat" in reverse["raw_prompt"]
    assert "cats" not in a_only["raw_prompt"]
    assert "walked" in mismatch["raw_prompt"]
    assert all(
        not control["raw_prompt"].endswith(" ")
        for control in (source, reverse, a_only, mismatch)
    )
    assert all(
        control["readout_position"] == len(control["token_ids"]) - 1
        for control in (source, reverse, a_only, mismatch)
    )
    verb_item = next(item for item in benchmark["items"] if item["relation_id"] == "past")
    adjective_item = next(
        item for item in benchmark["items"] if item["relation_id"] == "comparative"
    )
    assert {flip["relation_id"] for flip in verb_item["same_a_relation_flips"]} == {
        "gerund"
    }
    assert {
        flip["relation_id"] for flip in adjective_item["same_a_relation_flips"]
    } == {"superlative", "antonym"}


def test_suffix_independence_error_calculation():
    residual = torch.tensor([1.0, 2.0])
    logits = torch.tensor([3.0, 4.0, 5.0])
    exact = suffix_independence_errors(residual, residual, logits, logits, 2.0, 2.0)
    assert exact == {
        "residual_max_absolute_error": 0.0,
        "jlens_logits_max_absolute_error": 0.0,
        "relation_score_absolute_error": 0.0,
    }
    changed = suffix_independence_errors(
        residual, residual + 0.25, logits, logits + 0.5, 2.0, 2.75
    )
    assert changed["residual_max_absolute_error"] == 0.25
    assert changed["jlens_logits_max_absolute_error"] == 0.5
    assert changed["relation_score_absolute_error"] == 0.75


def _synthetic_readout_row(item_id, relation_id, behavior_correct):
    return {
        "lens_id": "semantic-100",
        "source_layer": 34,
        "position": "P_bridge",
        "variant": "jacobian",
        "prompt_id": item_id + "-T1",
        "item_id": item_id,
        "relation_id": relation_id,
        "template_id": "T1",
        "behavior_correct": behavior_correct,
        "six_way_correct": True,
        "predicted_relation": relation_id,
        "relation_reciprocal_rank": 0.5,
        "minimum_relation_rank": 2,
        "relation_margin": 1.0,
        "correct_relation_score": 3.0,
        "relation_hit_at_10": True,
        "answer_token_logit": 2.0,
        "nan_count": 0,
        "inf_count": 0,
    }


def test_all_and_behavior_correct_subsets_are_both_retained():
    rows = [
        _synthetic_readout_row("plural-001", "plural", True),
        _synthetic_readout_row("past-001", "past", False),
    ]
    summaries = _summarize_main(rows)
    overall = [row for row in summaries if row["group_type"] == "overall"]
    assert {row["subset"] for row in overall} == {
        "all",
        "behavior_correct",
        "behavior_incorrect",
    }
    assert next(row for row in overall if row["subset"] == "all")["n_records"] == 2


def _decision_inputs():
    bootstrap = []
    for baseline in ("row_permuted", "column_permuted", "matched_random"):
        bootstrap.append(
            {
                "primary_comparison": True,
                "group_type": "overall",
                "group": "overall",
                "metric": "relation_margin",
                "baseline": baseline,
                "ci95_low": 0.1,
            }
        )
        for template_id in TEMPLATE_IDS:
            bootstrap.append(
                {
                    "primary_comparison": True,
                    "group_type": "template",
                    "group": template_id,
                    "metric": "relation_margin",
                    "baseline": baseline,
                    "ci95_low": 0.1,
                }
            )
    margin_intervals = [
        {"relation_id": relation_id, "ci95_low": 0.1 if index < 4 else -0.1}
        for index, relation_id in enumerate(RELATION_IDS)
    ]
    flips = {
        relation_id: {"accuracy": 0.5, "switch_success_rate": 0.25}
        for relation_id in ("past", "gerund", "comparative", "superlative", "antonym")
    }
    input_diagnostics = {
        "paired_comparisons": [
            {"control_type": control, "group": "overall", "ci95_low": 0.1}
            for control in ("a_only", "b_only")
        ],
        "same_a_relation_flip": {"by_expected_relation": flips},
        "reversal": {
            "asymmetric_relations": {
                relation_id: {"paired_mean_difference": 0.5}
                for relation_id in RELATION_IDS
                if relation_id != "antonym"
            },
            "symmetric_relations": {"antonym": {"paired_mean_difference": 0.1}},
        },
    }
    return bootstrap, margin_intervals, input_diagnostics


def test_go_rule_requires_both_same_a_families_and_reversal_pattern():
    bootstrap, margins, controls = _decision_inputs()
    result = _classify(
        bootstrap,
        margins,
        controls,
        {"all_margin_directions_consistent": True},
        {"status": "passed"},
    )
    assert result["classification"] == "GO TO CAUSAL PILOT"

    confounded = copy.deepcopy(controls)
    confounded["same_a_relation_flip"]["by_expected_relation"]["gerund"][
        "switch_success_rate"
    ] = 0.0
    result = _classify(
        bootstrap,
        margins,
        confounded,
        {"all_margin_directions_consistent": True},
        {"status": "passed"},
    )
    assert result["classification"] == "NO-GO / CONFOUND"
