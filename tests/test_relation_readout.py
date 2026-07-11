import copy
import re
from types import SimpleNamespace

import pytest
import torch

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
