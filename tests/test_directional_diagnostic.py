import re
from types import SimpleNamespace

from experiments.directional_diagnostic_utils import (
    CANDIDATE_TEMPLATES,
    FAMILIES,
    build_candidate_prompts,
    build_directional_items,
    validate_directional_candidates,
)
from experiments.finalize_directional_diagnostic import behavior_gate_decision


class _Tokenizer:
    def __init__(self):
        self.ids = {}

    def __call__(self, text, **kwargs):
        matches = list(re.finditer(r"::|[A-Za-z]+|[?:;,.]", text))
        for match in matches:
            self.ids.setdefault(match.group(0), len(self.ids) + 1)
        result = {"input_ids": [self.ids[match.group(0)] for match in matches]}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = [match.span() for match in matches]
        return SimpleNamespace(**result)

    def decode(self, token_ids, **_kwargs):
        reverse = {value: key for key, value in self.ids.items()}
        return reverse[token_ids[0]]


def test_directional_candidates_are_balanced_disjoint_and_role_mapped():
    tokenizer = _Tokenizer()
    benchmark = build_directional_items(tokenizer)
    prompts = build_candidate_prompts(tokenizer, benchmark)
    result = validate_directional_candidates(benchmark, prompts, tokenizer)
    assert result["item_counts"] == {"development": 96, "evaluation": 192}
    assert result["prompt_counts"] == {
        "development": 96 * len(CANDIDATE_TEMPLATES),
        "evaluation": 192 * len(CANDIDATE_TEMPLATES),
    }
    assert benchmark["counts"]["evaluation"] == {family: 32 for family in FAMILIES}
    for item in benchmark["items"]:
        paired = next(
            other for other in benchmark["items"] if other["item_id"] == item["paired_item_id"]
        )
        assert item["source_pair_token_multiset"] == paired["source_pair_token_multiset"]
        assert item["fold_id"] == paired["fold_id"]


def test_behavior_gate_cannot_activate_below_frozen_threshold():
    behavior = {
        "minimum_accuracy": 0.8,
        "best_development_candidate": "C1",
        "selected_primary_template": None,
        "development_accuracy_by_template": {"C1": 0.59375},
        "evaluation_accuracy": 0.4635416666666667,
    }
    decision = behavior_gate_decision(behavior)
    assert decision["classification"] == "INCONCLUSIVE — BEHAVIOR PREREQUISITE NOT MET"
    assert not decision["representation_extraction_authorized"]
    assert not decision["causal_experiment_authorized"]
