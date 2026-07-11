"""Frozen benchmark and probe utilities for directional role-binding diagnostics."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.semantic_eval_utils import sha256_json

FAMILIES = (
    "plural",
    "past",
    "gerund",
    "comparative",
    "superlative",
    "antonym",
)
DIRECTIONAL_FAMILIES = FAMILIES[:-1]
DIRECTIONS = ("forward", "reverse")
POSITIONS = ("P_source", "P_bridge", "P_receiver", "P_apply")
LAYERS = (12, 24, 34)
PRIMARY_POSITIONS = ("P_source", "P_bridge")
SECONDARY_POSITIONS = ("P_receiver", "P_apply")
RIDGE_ALPHA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
PROBE_SEEDS = (20260712, 20260713, 20260714)
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 4040

NOUN_FORMS = (
    ("cat", "cats"),
    ("dog", "dogs"),
    ("car", "cars"),
    ("book", "books"),
    ("tree", "trees"),
    ("house", "houses"),
    ("chair", "chairs"),
    ("table", "tables"),
    ("bird", "birds"),
    ("flower", "flowers"),
    ("river", "rivers"),
    ("mountain", "mountains"),
    ("apple", "apples"),
    ("orange", "oranges"),
    ("teacher", "teachers"),
    ("student", "students"),
    ("friend", "friends"),
    ("parent", "parents"),
    ("king", "kings"),
    ("queen", "queens"),
    ("phone", "phones"),
    ("computer", "computers"),
    ("bottle", "bottles"),
    ("cup", "cups"),
)

VERB_FORMS = (
    ("walk", "walked", "walking"),
    ("jump", "jumped", "jumping"),
    ("talk", "talked", "talking"),
    ("play", "played", "playing"),
    ("work", "worked", "working"),
    ("look", "looked", "looking"),
    ("call", "called", "calling"),
    ("help", "helped", "helping"),
    ("open", "opened", "opening"),
    ("close", "closed", "closing"),
    ("clean", "cleaned", "cleaning"),
    ("cook", "cooked", "cooking"),
    ("wash", "washed", "washing"),
    ("watch", "watched", "watching"),
    ("visit", "visited", "visiting"),
    ("start", "started", "starting"),
    ("finish", "finished", "finishing"),
    ("move", "moved", "moving"),
    ("change", "changed", "changing"),
    ("ask", "asked", "asking"),
    ("answer", "answered", "answering"),
    ("follow", "followed", "following"),
    ("carry", "carried", "carrying"),
    ("study", "studied", "studying"),
)

ADJECTIVE_FORMS = (
    ("small", "smaller", "smallest", "large"),
    ("fast", "faster", "fastest", "slow"),
    ("young", "younger", "youngest", "old"),
    ("strong", "stronger", "strongest", "weak"),
    ("bright", "brighter", "brightest", "dark"),
    ("high", "higher", "highest", "low"),
    ("long", "longer", "longest", "short"),
    ("safe", "safer", "safest", "dangerous"),
    ("rich", "richer", "richest", "poor"),
    ("deep", "deeper", "deepest", "shallow"),
    ("wide", "wider", "widest", "narrow"),
    ("near", "nearer", "nearest", "far"),
    ("early", "earlier", "earliest", "late"),
    ("happy", "happier", "happiest", "sad"),
    ("easy", "easier", "easiest", "difficult"),
    ("simple", "simpler", "simplest", "complex"),
    ("tall", "taller", "tallest", "short"),
    ("short", "shorter", "shortest", "long"),
    ("dark", "darker", "darkest", "bright"),
    ("low", "lower", "lowest", "high"),
    ("old", "older", "oldest", "young"),
    ("weak", "weaker", "weakest", "strong"),
    ("quick", "quicker", "quickest", "slow"),
    ("cheap", "cheaper", "cheapest", "expensive"),
)

CANDIDATE_TEMPLATES = {
    "C1": {
        "prefix": "Complete the analogy with one word.\n ",
        "suffix": "\nAnswer:",
    },
    "C2": {
        "prefix": "Solve the analogy.\n ",
        "suffix": "\nThe missing word is",
    },
    "C3": {
        "prefix": "One word completes this analogy.\n ",
        "suffix": "\nAnswer with one word:",
    },
    "C4": {
        "prefix": "Analogy:\n ",
        "suffix": "\nIf {A} becomes {B}, then {C} becomes",
    },
    "C5": {
        "prefix": "Analogy:\n ",
        "suffix": "\n{A} changes to {B}; likewise, {C} changes to",
    },
    "C6": {
        "prefix": "Analogy:\n ",
        "suffix": "\nApply the same transformation to {C}. The answer is",
    },
    "C7": {
        "prefix": "Analogy:\n ",
        "suffix": "\n{A} maps to {B}. Therefore, {C} maps to",
    },
    "C8": {
        "prefix": "Analogy:\n ",
        "suffix": "\nGiven that {A} becomes {B}, the corresponding form of {C} is",
    },
    "C9": {
        "prefix": "Analogy:\n ",
        "suffix": "\nUsing the same change from {A} to {B}, change {C} to",
    },
}


def decode_token(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _family_forms() -> dict[str, tuple[tuple[str, str], ...]]:
    return {
        "plural": tuple(NOUN_FORMS),
        "past": tuple((base, past) for base, past, _ in VERB_FORMS),
        "gerund": tuple((base, gerund) for base, _, gerund in VERB_FORMS),
        "comparative": tuple(
            (base, comparative) for base, comparative, _, _ in ADJECTIVE_FORMS
        ),
        "superlative": tuple(
            (base, superlative) for base, _, superlative, _ in ADJECTIVE_FORMS
        ),
        "antonym": tuple((base, antonym) for base, _, _, antonym in ADJECTIVE_FORMS),
    }


def _token_record(tokenizer: Any, text: str) -> dict[str, Any]:
    raw = tokenizer(text, add_special_tokens=False).input_ids
    leading = tokenizer(" " + text, add_special_tokens=False).input_ids
    return {
        "text": text,
        "raw_token_ids": list(raw),
        "leading_space_token_ids": list(leading),
        "raw_fragments": [decode_token(tokenizer, token_id) for token_id in raw],
        "leading_space_fragments": [
            decode_token(tokenizer, token_id) for token_id in leading
        ],
    }


def build_directional_items(tokenizer: Any) -> dict[str, Any]:
    forms = _family_forms()
    items = []
    pools = {}
    for family in FAMILIES:
        rows = forms[family]
        dev_source, dev_receiver = rows[:4], rows[4:8]
        eval_source, eval_receiver = rows[8:16], rows[16:24]
        pools[family] = {
            "development_source": [row[0] for row in dev_source],
            "development_receiver": [row[0] for row in dev_receiver],
            "evaluation_source": [row[0] for row in eval_source],
            "evaluation_receiver": [row[0] for row in eval_receiver],
        }
        split_specs = (
            ("development", dev_source, dev_receiver, 2),
            ("evaluation", eval_source, eval_receiver, 4),
        )
        for split, source_pool, receiver_pool, fold_count in split_specs:
            source_per_fold = len(source_pool) // fold_count
            receiver_per_fold = len(receiver_pool) // fold_count
            for fold in range(fold_count):
                fold_sources = source_pool[
                    fold * source_per_fold : (fold + 1) * source_per_fold
                ]
                fold_receivers = receiver_pool[
                    fold * receiver_per_fold : (fold + 1) * receiver_per_fold
                ]
                for source_index, source_pair in enumerate(fold_sources):
                    for receiver_index, receiver_pair in enumerate(fold_receivers):
                        pair_id = (
                            f"{family}-{split}-f{fold}-s{source_index}-r{receiver_index}"
                        )
                        orientations = (
                            ("forward", source_pair, receiver_pair),
                            (
                                "reverse",
                                (source_pair[1], source_pair[0]),
                                (receiver_pair[1], receiver_pair[0]),
                            ),
                        )
                        pair_items = []
                        for direction, source, receiver in orientations:
                            direction_label = (
                                direction if family in DIRECTIONAL_FAMILIES else "symmetric"
                            )
                            core = {
                                "item_id": f"{pair_id}-{direction}",
                                "orientation_pair_id": pair_id,
                                "split": split,
                                "fold_id": fold,
                                "family": family,
                                "direction": direction,
                                "conditional_direction_label": direction_label,
                                "joint_label": (
                                    f"{family}:{direction}"
                                    if family in DIRECTIONAL_FAMILIES
                                    else "antonym:symmetric"
                                ),
                                "A": source[0],
                                "B": source[1],
                                "C": receiver[0],
                                "D": receiver[1],
                                "source_lexeme_family": source_pair[0],
                                "receiver_lexeme_family": receiver_pair[0],
                                "lexemes": {
                                    role: _token_record(tokenizer, text)
                                    for role, text in zip(
                                        ("A", "B", "C", "D"),
                                        (source[0], source[1], receiver[0], receiver[1]),
                                        strict=True,
                                    )
                                },
                            }
                            pair_items.append(
                                {**core, "item_sha256": sha256_json(core)}
                            )
                        forward, reverse = pair_items
                        forward["paired_item_id"] = reverse["item_id"]
                        reverse["paired_item_id"] = forward["item_id"]
                        forward["source_pair_token_multiset"] = sorted(
                            forward["lexemes"][role]["leading_space_token_ids"][0]
                            for role in ("A", "B")
                        )
                        reverse["source_pair_token_multiset"] = sorted(
                            reverse["lexemes"][role]["leading_space_token_ids"][0]
                            for role in ("A", "B")
                        )
                        for pair_item in pair_items:
                            pair_item["item_sha256"] = sha256_json(
                                {
                                    key: value
                                    for key, value in pair_item.items()
                                    if key != "item_sha256"
                                }
                            )
                        items.extend(pair_items)
    result = {
        "schema_version": 1,
        "research_question": (
            "whether full-analogy solving forms and reuses a direction-sensitive, "
            "role-bound relation representation"
        ),
        "interpretation_boundary": (
            "J-space is one candidate readout space; this benchmark does not test or "
            "presuppose a global-workspace theory"
        ),
        "families": list(FAMILIES),
        "directional_families": list(DIRECTIONAL_FAMILIES),
        "pools": pools,
        "items": items,
        "counts": {
            split: dict(
                Counter(
                    item["family"] for item in items if item["split"] == split
                )
            )
            for split in ("development", "evaluation")
        },
    }
    result["definition_sha256"] = sha256_json(result)
    return result


def _char_token_range(
    offsets: Sequence[Sequence[int]], start: int, end: int
) -> list[int]:
    indices = [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > start and token_start < end
    ]
    if not indices:
        raise ValueError("character range has no tokens")
    return [indices[0], indices[-1] + 1]


def render_directional_prompt(
    tokenizer: Any,
    item: dict[str, Any],
    template_id: str,
    *,
    replacements: dict[str, str] | None = None,
) -> dict[str, Any]:
    template = CANDIDATE_TEMPLATES[template_id]
    values = {role: item[role] for role in ("A", "B", "C", "D")}
    if replacements:
        values.update(replacements)
    prefix = template["prefix"]
    formal = f"{values['A']} : {values['B']} :: {values['C']} : ?"
    suffix = template["suffix"].format(**values)
    raw_prompt = prefix + formal + suffix
    a_start = len(prefix)
    a_end = a_start + len(values["A"])
    b_start = a_end + len(" : ")
    b_end = b_start + len(values["B"])
    bridge_start = b_end + 1
    bridge_end = bridge_start + 2
    c_start = b_end + len(" :: ")
    c_end = c_start + len(values["C"])
    encoded = tokenizer(
        raw_prompt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded.input_ids)
    offsets = [list(pair) for pair in encoded.offset_mapping]
    ranges = {
        "A": _char_token_range(offsets, a_start, a_end),
        "B": _char_token_range(offsets, b_start, b_end),
        "bridge": _char_token_range(offsets, bridge_start, bridge_end),
        "C": _char_token_range(offsets, c_start, c_end),
    }
    positions = {
        "P_source": ranges["B"][1] - 1,
        "P_bridge": ranges["bridge"][1] - 1,
        "P_receiver": ranges["C"][1] - 1,
        "P_apply": len(token_ids) - 1,
    }
    core = {
        "prompt_id": f"{item['item_id']}-{template_id}",
        "item_id": item["item_id"],
        "split": item["split"],
        "fold_id": item["fold_id"],
        "family": item["family"],
        "direction": item["direction"],
        "conditional_direction_label": item["conditional_direction_label"],
        "joint_label": item["joint_label"],
        "template_id": template_id,
        "raw_prompt": raw_prompt,
        "token_ids": token_ids,
        "decoded_fragments": [decode_token(tokenizer, token_id) for token_id in token_ids],
        "offset_mapping": offsets,
        "token_ranges": ranges,
        "role_positions": positions,
        "answer_token_id": item["lexemes"]["D"]["leading_space_token_ids"][0],
        "answer_fragment": item["lexemes"]["D"]["leading_space_fragments"][0],
        "replacements": replacements or {},
    }
    return {**core, "prompt_sha256": sha256_json(core)}


def build_candidate_prompts(tokenizer: Any, benchmark: dict[str, Any]) -> dict[str, Any]:
    prompts = [
        render_directional_prompt(tokenizer, item, template_id)
        for item in benchmark["items"]
        for template_id in CANDIDATE_TEMPLATES
    ]
    result = {
        "schema_version": 1,
        "benchmark_definition_sha256": benchmark["definition_sha256"],
        "candidate_templates": CANDIDATE_TEMPLATES,
        "template_selection_policy": {
            "metric": "development exact next-token accuracy",
            "minimum_accuracy": 0.8,
            "tie_break": "lexicographically smallest template ID",
            "representation_outputs_forbidden_during_selection": True,
            "evaluation_gate": "selected template must also reach >=0.8 on evaluation lexemes",
            "secondary_template_order": [
                "C1",
                "C4",
                "C7",
                "C2",
                "C5",
                "C8",
                "C3",
                "C6",
                "C9",
            ],
            "secondary_template_rule": (
                "take the first two IDs in secondary_template_order excluding the "
                "behavior-selected primary template"
            ),
        },
        "prompts": prompts,
        "counts": dict(Counter(prompt["split"] for prompt in prompts)),
    }
    result["definition_sha256"] = sha256_json(result)
    return result


def validate_directional_candidates(
    benchmark: dict[str, Any], prompt_manifest: dict[str, Any], tokenizer: Any
) -> dict[str, Any]:
    benchmark_payload = {
        key: value for key, value in benchmark.items() if key != "definition_sha256"
    }
    if sha256_json(benchmark_payload) != benchmark["definition_sha256"]:
        raise ValueError("directional benchmark hash mismatch")
    prompt_payload = {
        key: value for key, value in prompt_manifest.items() if key != "definition_sha256"
    }
    if sha256_json(prompt_payload) != prompt_manifest["definition_sha256"]:
        raise ValueError("directional prompt hash mismatch")
    items = benchmark["items"]
    item_by_id = {item["item_id"]: item for item in items}
    if len(item_by_id) != len(items):
        raise ValueError("duplicate directional item ID")
    for family in FAMILIES:
        pool = benchmark["pools"][family]
        dev = set(pool["development_source"]) | set(pool["development_receiver"])
        evaluation = set(pool["evaluation_source"]) | set(pool["evaluation_receiver"])
        if dev & evaluation:
            raise ValueError(f"development/evaluation overlap for {family}")
        if set(pool["evaluation_source"]) & set(pool["evaluation_receiver"]):
            raise ValueError(f"evaluation source/receiver overlap for {family}")
    for item in items:
        if any(
            len(item["lexemes"][role]["leading_space_token_ids"]) != 1
            for role in ("A", "B", "C", "D")
        ):
            raise ValueError(f"non-single-token directional lexeme: {item['item_id']}")
        paired = item_by_id[item["paired_item_id"]]
        if item["source_pair_token_multiset"] != paired["source_pair_token_multiset"]:
            raise ValueError(f"source-pair multiset mismatch: {item['item_id']}")
        if item["fold_id"] != paired["fold_id"]:
            raise ValueError("orientation pair split across folds")
    for prompt in prompt_manifest["prompts"]:
        runtime = tokenizer(prompt["raw_prompt"], add_special_tokens=False).input_ids
        if runtime != prompt["token_ids"]:
            raise ValueError(f"retokenization mismatch: {prompt['prompt_id']}")
        if any(
            prompt["token_ranges"][role][1] - prompt["token_ranges"][role][0] != 1
            for role in ("A", "B", "C")
        ):
            raise ValueError(f"multi-token prompt role: {prompt['prompt_id']}")
        positions = prompt["role_positions"]
        if not (
            positions["P_source"] < positions["P_bridge"]
            < positions["P_receiver"] < positions["P_apply"]
        ):
            raise ValueError(f"invalid role positions: {prompt['prompt_id']}")
    return {
        "status": "passed",
        "item_counts": dict(Counter(item["split"] for item in items)),
        "prompt_counts": dict(
            Counter(prompt["split"] for prompt in prompt_manifest["prompts"])
        ),
        "templates": list(CANDIDATE_TEMPLATES),
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
