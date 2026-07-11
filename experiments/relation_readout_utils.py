"""Frozen data and metric utilities for the controlled relation-readout pilot."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.semantic_eval_utils import (
    CONTROL_SEEDS,
    paired_bootstrap_interval,
    sha256_json,
    spearman_correlation,
    stable_topk,
    token_rank,
)

RELATION_IDS = (
    "plural",
    "past",
    "gerund",
    "comparative",
    "superlative",
    "antonym",
)
ASYMMETRIC_RELATIONS = frozenset(RELATION_IDS[:-1])
SYMMETRIC_RELATIONS = frozenset({"antonym"})
SOURCE_LAYERS = (12, 24, 34)
PRIMARY_LAYER = 34
ROLE_NAMES = ("P_source", "P_bridge", "P_receiver", "P_apply")
TEMPLATE_IDS = ("T1", "T2", "T3")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = CONTROL_SEEDS["paired_bootstrap"]

TEMPLATES = {
    "T1": {
        "prefix": "Complete the analogy: ",
        "between_a_b": " : ",
        "bridge": " :: ",
        "after_c": " :",
        "description": "Complete the analogy: {A} : {B} :: {C} :",
    },
    "T2": {
        "prefix": "",
        "between_a_b": " is to ",
        "bridge": " as ",
        "after_c": " is to",
        "description": "{A} is to {B} as {C} is to",
    },
    "T3": {
        "prefix": "If ",
        "between_a_b": " becomes ",
        "bridge": ", then ",
        "after_c": " becomes",
        "description": "If {A} becomes {B}, then {C} becomes",
    },
}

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
)

ALIAS_CANDIDATES = {
    "plural": ("plural",),
    "past": ("past", "tense"),
    "gerund": ("gerund", "ing"),
    "comparative": ("comparative", "more"),
    "superlative": ("superlative", "most", "maximum"),
    "antonym": ("antonym", "opposite"),
}


def decode_token(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def tokenization_record(tokenizer: Any, text: str) -> dict[str, Any]:
    raw_ids = tokenizer(text, add_special_tokens=False).input_ids
    leading_ids = tokenizer(" " + text, add_special_tokens=False).input_ids
    return {
        "text": text,
        "raw_token_ids": raw_ids,
        "raw_fragments": [decode_token(tokenizer, token_id) for token_id in raw_ids],
        "leading_space_token_ids": leading_ids,
        "leading_space_fragments": [
            decode_token(tokenizer, token_id) for token_id in leading_ids
        ],
    }


def _relation_forms() -> dict[str, tuple[tuple[str, str], ...]]:
    return {
        "plural": tuple((base, plural) for base, plural in NOUN_FORMS),
        "past": tuple((base, past) for base, past, _ in VERB_FORMS),
        "gerund": tuple((base, gerund) for base, _, gerund in VERB_FORMS),
        "comparative": tuple(
            (base, comparative)
            for base, comparative, _, _ in ADJECTIVE_FORMS
        ),
        "superlative": tuple(
            (base, superlative)
            for base, _, superlative, _ in ADJECTIVE_FORMS
        ),
        "antonym": tuple((base, antonym) for base, _, _, antonym in ADJECTIVE_FORMS),
    }


def _alternate_forms(base: str, relation_id: str) -> list[dict[str, str]]:
    if relation_id in {"past", "gerund"}:
        row = next(row for row in VERB_FORMS if row[0] == base)
        values = {"past": row[1], "gerund": row[2]}
    elif relation_id in {"comparative", "superlative", "antonym"}:
        row = next(row for row in ADJECTIVE_FORMS if row[0] == base)
        values = {"comparative": row[1], "superlative": row[2], "antonym": row[3]}
    else:
        return []
    return [
        {"relation_id": other_relation, "B": value}
        for other_relation, value in values.items()
        if other_relation != relation_id
    ]


def build_relation_items(tokenizer: Any) -> dict[str, Any]:
    forms = _relation_forms()
    items: list[dict[str, Any]] = []
    relation_metadata: dict[str, Any] = {}
    rotations = (0, 3, 5)
    for relation_id in RELATION_IDS:
        relation_forms = forms[relation_id]
        source_pool = relation_forms[:8]
        receiver_pool = relation_forms[8:16]
        relation_metadata[relation_id] = {
            "directionality": (
                "symmetric" if relation_id in SYMMETRIC_RELATIONS else "asymmetric"
            ),
            "definition_source": (
                "manually curated regular English morphology"
                if relation_id != "antonym"
                else "manually curated context-independent English antonym pairs"
            ),
            "source_lexeme_pool": [pair[0] for pair in source_pool],
            "receiver_lexeme_pool": [pair[0] for pair in receiver_pool],
        }
        item_number = 0
        for source_index, (a_text, b_text) in enumerate(source_pool):
            for rotation in rotations:
                item_number += 1
                c_text, d_text = receiver_pool[(source_index + rotation) % 8]
                same_a_flips = _alternate_forms(a_text, relation_id)
                if same_a_flips:
                    mismatch = same_a_flips[0]
                else:
                    mismatch = {
                        "relation_id": "past",
                        "B": VERB_FORMS[source_index][1],
                    }
                lexemes = {
                    role: {
                        "lemma": lemma,
                        **tokenization_record(tokenizer, text),
                    }
                    for role, lemma, text in (
                        ("A", a_text, a_text),
                        ("B", a_text, b_text),
                        ("C", c_text, c_text),
                        ("D", c_text, d_text),
                    )
                }
                item_core = {
                    "item_id": f"{relation_id}-{item_number:03d}",
                    "relation_id": relation_id,
                    "directionality": relation_metadata[relation_id]["directionality"],
                    "definition_source": relation_metadata[relation_id][
                        "definition_source"
                    ],
                    "A": a_text,
                    "B": b_text,
                    "C": c_text,
                    "D": d_text,
                    "source_pool_index": source_index,
                    "receiver_pool_index": (source_index + rotation) % 8,
                    "lexemes": lexemes,
                    "mismatched_pair_control": mismatch,
                    "same_a_relation_flips": same_a_flips,
                }
                items.append({**item_core, "item_sha256": sha256_json(item_core)})
    definition = {
        "schema_version": 1,
        "relations": relation_metadata,
        "item_count": len(items),
        "items_per_relation": dict(Counter(item["relation_id"] for item in items)),
        "construction": {
            "items_per_relation": 24,
            "source_pool_size": 8,
            "receiver_pool_size": 8,
            "receiver_rotations": list(rotations),
            "source_receiver_lemma_overlap_per_relation": 0,
            "candidate_policy": (
                "manual regular/context-independent forms; actual prompt occurrences and "
                "answer continuation must each be one tokenizer token"
            ),
        },
        "items": items,
    }
    definition["definition_sha256"] = sha256_json(definition)
    return definition


def build_alias_manifest(tokenizer: Any, tokenizer_sha256: str) -> dict[str, Any]:
    relations: dict[str, Any] = {}
    token_to_relation: dict[int, str] = {}
    for relation_id in RELATION_IDS:
        candidates = []
        accepted: list[dict[str, Any]] = []
        for alias in ALIAS_CANDIDATES[relation_id]:
            record = tokenization_record(tokenizer, alias)
            forms = []
            if len(record["raw_token_ids"]) == 1:
                forms.append(
                    {
                        "form": "raw",
                        "text": alias,
                        "token_id": record["raw_token_ids"][0],
                        "fragment": record["raw_fragments"][0],
                    }
                )
            if len(record["leading_space_token_ids"]) == 1:
                forms.append(
                    {
                        "form": "leading_space",
                        "text": " " + alias,
                        "token_id": record["leading_space_token_ids"][0],
                        "fragment": record["leading_space_fragments"][0],
                    }
                )
            candidate = {**record, "accepted_single_token_forms": forms}
            candidate["alias_sha256"] = sha256_json(candidate)
            candidates.append(candidate)
            accepted.extend(forms)
        deduplicated = []
        seen: set[int] = set()
        for form in accepted:
            token_id = int(form["token_id"])
            if token_id in seen:
                continue
            if token_id in token_to_relation:
                raise ValueError(
                    f"alias token {token_id} shared by {relation_id} and "
                    f"{token_to_relation[token_id]}"
                )
            seen.add(token_id)
            token_to_relation[token_id] = relation_id
            deduplicated.append(form)
        if not deduplicated:
            raise ValueError(f"no legal six-way label token for {relation_id}")
        relations[relation_id] = {
            "semantic_candidates": list(ALIAS_CANDIDATES[relation_id]),
            "candidates": candidates,
            "primary_alias_tokens": deduplicated,
            "primary_token_ids": [form["token_id"] for form in deduplicated],
            "full_vocabulary_rank_available": bool(deduplicated),
            "six_way_score_available": True,
        }
    manifest = {
        "schema_version": 1,
        "tokenizer_sha256": tokenizer_sha256,
        "freeze_policy": {
            "raw_and_leading_space_forms_checked": True,
            "only_complete_single_token_forms_accepted": True,
            "token_ids_deduplicated_within_relation": True,
            "token_ids_disjoint_across_relations": True,
            "frozen_before_model_or_lens_output": True,
            "no_posthoc_synonyms": True,
        },
        "relations": relations,
    }
    manifest["definition_sha256"] = sha256_json(
        {key: value for key, value in manifest.items() if key != "definition_sha256"}
    )
    return manifest


def _append_segment(parts: list[str], text: str) -> tuple[int, int]:
    start = sum(len(part) for part in parts)
    parts.append(text)
    return start, start + len(text)


def _token_range_for_chars(
    offsets: Sequence[Sequence[int]], char_range: tuple[int, int]
) -> list[int]:
    start, end = char_range
    indices = [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > start and token_start < end
    ]
    if not indices:
        raise ValueError(f"character range {char_range} has no token")
    return [indices[0], indices[-1] + 1]


def render_prompt(tokenizer: Any, item: dict[str, Any], template_id: str) -> dict[str, Any]:
    template = TEMPLATES[template_id]
    parts: list[str] = []
    _append_segment(parts, template["prefix"])
    a_chars = _append_segment(parts, item["A"])
    _append_segment(parts, template["between_a_b"])
    b_chars = _append_segment(parts, item["B"])
    bridge_segment_chars = _append_segment(parts, template["bridge"])
    bridge_text = template["bridge"]
    bridge_chars = (
        bridge_segment_chars[0] + len(bridge_text) - len(bridge_text.lstrip()),
        bridge_segment_chars[1] - len(bridge_text) + len(bridge_text.rstrip()),
    )
    c_chars = _append_segment(parts, item["C"])
    _append_segment(parts, template["after_c"])
    raw_prompt = "".join(parts)
    encoded = tokenizer(
        raw_prompt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded.input_ids)
    offsets = [list(pair) for pair in encoded.offset_mapping]
    ranges = {
        "A": _token_range_for_chars(offsets, a_chars),
        "B": _token_range_for_chars(offsets, b_chars),
        "C": _token_range_for_chars(offsets, c_chars),
        "bridge": _token_range_for_chars(offsets, bridge_chars),
    }
    positions = {
        "P_source": ranges["B"][1] - 1,
        "P_bridge": ranges["bridge"][1] - 1,
        "P_receiver": ranges["C"][1] - 1,
        "P_apply": len(token_ids) - 1,
    }
    prompt_core = {
        "prompt_id": f"{item['item_id']}-{template_id}",
        "item_id": item["item_id"],
        "relation_id": item["relation_id"],
        "template_id": template_id,
        "raw_prompt": raw_prompt,
        "token_ids": token_ids,
        "decoded_fragments": [decode_token(tokenizer, token_id) for token_id in token_ids],
        "offset_mapping": offsets,
        "character_ranges": {
            "A": list(a_chars),
            "B": list(b_chars),
            "C": list(c_chars),
            "bridge": list(bridge_chars),
        },
        "token_ranges": ranges,
        "role_positions": positions,
        "answer_token_id": item["lexemes"]["D"]["leading_space_token_ids"][0],
        "answer_fragment": item["lexemes"]["D"]["leading_space_fragments"][0],
    }
    return {**prompt_core, "prompt_sha256": sha256_json(prompt_core)}


def render_control_prompt(
    tokenizer: Any,
    item: dict[str, Any],
    template_id: str,
    control_type: str,
    *,
    replacement_b: str | None = None,
    expected_relation: str | None = None,
) -> dict[str, Any]:
    """Render a source-prefix input control ending at its bridge position."""
    template = TEMPLATES[template_id]
    if control_type == "a_only":
        body = item["A"] + template["bridge"]
    elif control_type == "b_only":
        body = item["B"] + template["bridge"]
    else:
        if control_type == "source_pair":
            a_text, b_text = item["A"], item["B"]
        elif control_type == "reversed_pair":
            a_text, b_text = item["B"], item["A"]
        elif control_type in {"mismatched_pair", "same_a_relation_flip"}:
            if replacement_b is None:
                raise ValueError(f"{control_type} requires replacement_b")
            a_text, b_text = item["A"], replacement_b
        else:
            raise ValueError(f"unknown input control: {control_type}")
        body = a_text + template["between_a_b"] + b_text + template["bridge"]
    # A trailing separator space is absorbed into C's lexical token in the full
    # prompt.  Strip it here so the control ends on the identical bridge token
    # instead of creating a standalone whitespace token.
    raw_prompt = (template["prefix"] + body).rstrip()
    token_ids = tokenizer(raw_prompt, add_special_tokens=False).input_ids
    if not token_ids:
        raise ValueError("control prompt tokenization is empty")
    control_core = {
        "control_id": (
            f"{item['item_id']}-{template_id}-{control_type}"
            + (f"-{expected_relation}" if expected_relation else "")
        ),
        "item_id": item["item_id"],
        "template_id": template_id,
        "control_type": control_type,
        "raw_prompt": raw_prompt,
        "token_ids": list(token_ids),
        "decoded_fragments": [decode_token(tokenizer, token_id) for token_id in token_ids],
        "readout_position": len(token_ids) - 1,
        "original_relation": item["relation_id"],
        "expected_relation": expected_relation or item["relation_id"],
        "replacement_b": replacement_b,
    }
    return {**control_core, "control_sha256": sha256_json(control_core)}


def build_prompt_manifest(
    tokenizer: Any,
    tokenizer_sha256: str,
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    prompts = [
        render_prompt(tokenizer, item, template_id)
        for item in benchmark["items"]
        for template_id in TEMPLATE_IDS
    ]
    manifest = {
        "schema_version": 1,
        "tokenizer_sha256": tokenizer_sha256,
        "benchmark_definition_sha256": benchmark["definition_sha256"],
        "templates": TEMPLATES,
        "role_position_semantics": {
            "P_source": "residual immediately after the B lexical token",
            "P_bridge": "residual after the frozen bridge separating B and C",
            "P_receiver": "residual immediately after the C lexical token",
            "P_apply": "final prompt residual whose next-token logits predict D",
            "indexing": "zero-based token indices derived from frozen character-to-token ranges",
        },
        "prompt_count": len(prompts),
        "prompts": prompts,
    }
    manifest["definition_sha256"] = sha256_json(
        {key: value for key, value in manifest.items() if key != "definition_sha256"}
    )
    return manifest


def _ngrams(values: Sequence[int], size: int) -> set[tuple[int, ...]]:
    return {
        tuple(values[index : index + size])
        for index in range(max(0, len(values) - size + 1))
    }


def validate_no_overlap(
    prompts: Sequence[dict[str, Any]], reference_records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    reference_raw = {record["raw"] for record in reference_records}
    reference_tokens = {tuple(record["token_ids"]) for record in reference_records}
    reference_8grams = set().union(
        *(_ngrams(record["token_ids"], 8) for record in reference_records)
    )
    raw_matches = []
    token_matches = []
    ngram_matches = []
    for prompt in prompts:
        if prompt["raw_prompt"] in reference_raw:
            raw_matches.append(prompt["prompt_id"])
        if tuple(prompt["token_ids"]) in reference_tokens:
            token_matches.append(prompt["prompt_id"])
        overlap = _ngrams(prompt["token_ids"], 8) & reference_8grams
        if overlap:
            ngram_matches.append(
                {"prompt_id": prompt["prompt_id"], "overlap_count": len(overlap)}
            )
    result = {
        "reference_record_count": len(reference_records),
        "raw_exact_matches": raw_matches,
        "token_sequence_exact_matches": token_matches,
        "eight_token_ngram_matches": ngram_matches,
    }
    if raw_matches or token_matches or ngram_matches:
        raise ValueError(f"relation pilot overlap detected: {result}")
    return result


def validate_frozen_relation_data(
    benchmark: dict[str, Any],
    aliases: dict[str, Any],
    prompt_manifest: dict[str, Any],
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    benchmark_payload = {
        key: benchmark[key]
        for key in (
            "schema_version",
            "relations",
            "item_count",
            "items_per_relation",
            "construction",
            "items",
        )
    }
    if sha256_json(benchmark_payload) != benchmark["definition_sha256"]:
        raise ValueError("benchmark definition hash mismatch")
    alias_payload = {
        key: value for key, value in aliases.items() if key != "definition_sha256"
    }
    if sha256_json(alias_payload) != aliases["definition_sha256"]:
        raise ValueError("alias definition hash mismatch")
    prompt_payload = {
        key: value
        for key, value in prompt_manifest.items()
        if key != "definition_sha256"
    }
    if sha256_json(prompt_payload) != prompt_manifest["definition_sha256"]:
        raise ValueError("prompt definition hash mismatch")
    if benchmark["item_count"] != 144:
        raise ValueError("relation pilot must contain exactly 144 frozen items")
    if set(benchmark["items_per_relation"]) != set(RELATION_IDS) or any(
        count != 24 for count in benchmark["items_per_relation"].values()
    ):
        raise ValueError("relation balance mismatch")
    if prompt_manifest["prompt_count"] != 432:
        raise ValueError("template balance mismatch")
    if aliases["tokenizer_sha256"] != prompt_manifest["tokenizer_sha256"]:
        raise ValueError("alias/prompt tokenizer fingerprint mismatch")
    item_by_id = {item["item_id"]: item for item in benchmark["items"]}
    if len(item_by_id) != len(benchmark["items"]):
        raise ValueError("duplicate item ID")
    analogies = [(item["A"], item["B"], item["C"], item["D"]) for item in benchmark["items"]]
    if len(set(analogies)) != len(analogies):
        raise ValueError("duplicate full analogy")
    for relation_id, metadata in benchmark["relations"].items():
        if set(metadata["source_lexeme_pool"]) & set(metadata["receiver_lexeme_pool"]):
            raise ValueError(f"source/receiver pool overlap for {relation_id}")
        expected_direction = "symmetric" if relation_id == "antonym" else "asymmetric"
        if metadata["directionality"] != expected_direction:
            raise ValueError(f"directionality mismatch for {relation_id}")
    alias_ids = {
        token_id
        for relation in aliases["relations"].values()
        for token_id in relation["primary_token_ids"]
    }
    if any(not aliases["relations"][relation_id]["primary_token_ids"] for relation_id in RELATION_IDS):
        raise ValueError("empty relation alias set")
    template_counts = Counter()
    for prompt in prompt_manifest["prompts"]:
        item = item_by_id[prompt["item_id"]]
        if prompt["relation_id"] != item["relation_id"]:
            raise ValueError("prompt/item relation mismatch")
        template_counts[prompt["template_id"]] += 1
        if prompt["answer_token_id"] in alias_ids:
            raise ValueError("answer token collides with relation alias token")
        ranges = prompt["token_ranges"]
        if any(ranges[role][1] - ranges[role][0] != 1 for role in ("A", "B", "C")):
            raise ValueError(f"multi-token lexical role: {prompt['prompt_id']}")
        positions = prompt["role_positions"]
        if not (
            0 <= positions["P_source"] < positions["P_bridge"]
            < positions["P_receiver"] < positions["P_apply"] < len(prompt["token_ids"])
        ):
            raise ValueError(f"invalid role positions: {prompt['prompt_id']}")
        if len(item["lexemes"]["D"]["leading_space_token_ids"]) != 1:
            raise ValueError(f"multi-token answer: {item['item_id']}")
        if tokenizer is not None:
            runtime = tokenizer(prompt["raw_prompt"], add_special_tokens=False).input_ids
            if runtime != prompt["token_ids"]:
                raise ValueError(f"prompt retokenization mismatch: {prompt['prompt_id']}")
        prompt_core = {
            key: value for key, value in prompt.items() if key != "prompt_sha256"
        }
        if sha256_json(prompt_core) != prompt["prompt_sha256"]:
            raise ValueError(f"prompt hash mismatch: {prompt['prompt_id']}")
    if template_counts != Counter({template_id: 144 for template_id in TEMPLATE_IDS}):
        raise ValueError("template count mismatch")
    for item in benchmark["items"]:
        item_core = {key: value for key, value in item.items() if key != "item_sha256"}
        if sha256_json(item_core) != item["item_sha256"]:
            raise ValueError(f"item hash mismatch: {item['item_id']}")
        if item["lexemes"]["A"]["lemma"] == item["lexemes"]["C"]["lemma"]:
            raise ValueError(f"same source and receiver lemma: {item['item_id']}")
    return {
        "status": "passed",
        "item_count": len(benchmark["items"]),
        "prompt_count": len(prompt_manifest["prompts"]),
        "relation_counts": dict(Counter(item["relation_id"] for item in benchmark["items"])),
        "template_counts": dict(template_counts),
        "alias_coverage": {
            relation_id: len(aliases["relations"][relation_id]["primary_token_ids"])
            for relation_id in RELATION_IDS
        },
    }


def relation_scores(
    logits: torch.Tensor, alias_token_ids: dict[str, Sequence[int]]
) -> dict[str, Any]:
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("relation logits must be finite one-dimensional full-vocabulary logits")
    scores = {
        relation_id: float(
            torch.logsumexp(logits[list(alias_token_ids[relation_id])].float(), dim=0)
        )
        for relation_id in RELATION_IDS
    }
    predicted = max(RELATION_IDS, key=lambda relation_id: (scores[relation_id], -RELATION_IDS.index(relation_id)))
    return {"scores": scores, "predicted_relation": predicted}


def score_relation_logits(
    logits: torch.Tensor,
    correct_relation: str,
    alias_token_ids: dict[str, Sequence[int]],
    *,
    top_k: int = 50,
) -> dict[str, Any]:
    if correct_relation not in RELATION_IDS:
        raise ValueError(f"unknown relation: {correct_relation}")
    relation_result = relation_scores(logits, alias_token_ids)
    correct_ids = list(alias_token_ids[correct_relation])
    ranks = [token_rank(logits, token_id) for token_id in correct_ids]
    best_rank = min(ranks)
    incorrect = {
        relation_id: score
        for relation_id, score in relation_result["scores"].items()
        if relation_id != correct_relation
    }
    correct_score = relation_result["scores"][correct_relation]
    best_incorrect_relation = max(incorrect, key=incorrect.get)
    values, ids = stable_topk(logits, min(top_k, logits.numel()))
    return {
        "relation_alias_token_ids": correct_ids,
        "relation_alias_logits": [float(logits[token_id]) for token_id in correct_ids],
        "relation_alias_ranks": ranks,
        "minimum_relation_rank": best_rank,
        "relation_reciprocal_rank": 1.0 / best_rank,
        **{f"relation_hit_at_{k}": best_rank <= k for k in (1, 5, 10, 50)},
        "relation_scores": relation_result["scores"],
        "correct_relation_score": correct_score,
        "incorrect_relation_scores": incorrect,
        "best_incorrect_relation": best_incorrect_relation,
        "best_incorrect_relation_score": incorrect[best_incorrect_relation],
        "relation_margin": correct_score - incorrect[best_incorrect_relation],
        "predicted_relation": relation_result["predicted_relation"],
        "six_way_correct": relation_result["predicted_relation"] == correct_relation,
        "top_k_token_ids": ids.tolist(),
        "top_k_logits": values.float().tolist(),
    }


def macro_f1(correct: Sequence[str], predicted: Sequence[str]) -> float:
    if len(correct) != len(predicted) or not correct:
        raise ValueError("macro F1 inputs must be non-empty and aligned")
    values = []
    for relation_id in RELATION_IDS:
        true_positive = sum(
            expected == relation_id and got == relation_id
            for expected, got in zip(correct, predicted, strict=True)
        )
        false_positive = sum(
            expected != relation_id and got == relation_id
            for expected, got in zip(correct, predicted, strict=True)
        )
        false_negative = sum(
            expected == relation_id and got != relation_id
            for expected, got in zip(correct, predicted, strict=True)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        values.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(statistics_mean(values))


def statistics_mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average empty values")
    return float(sum(values) / len(values))


def pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("correlation inputs must have equal length >= 2")
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    if left_array.std() == 0 or right_array.std() == 0:
        return 0.0
    return float(np.corrcoef(left_array, right_array)[0, 1])


def suffix_independence_errors(
    left_residual: torch.Tensor,
    right_residual: torch.Tensor,
    left_logits: torch.Tensor,
    right_logits: torch.Tensor,
    left_relation_score: float,
    right_relation_score: float,
) -> dict[str, float]:
    if left_residual.shape != right_residual.shape:
        raise ValueError("suffix residual shapes differ")
    if left_logits.shape != right_logits.shape:
        raise ValueError("suffix logit shapes differ")
    return {
        "residual_max_absolute_error": float(
            (left_residual.float() - right_residual.float()).abs().max()
        ),
        "jlens_logits_max_absolute_error": float(
            (left_logits.float() - right_logits.float()).abs().max()
        ),
        "relation_score_absolute_error": abs(
            float(left_relation_score) - float(right_relation_score)
        ),
    }


def relation_bootstrap(
    candidate: Sequence[float], baseline: Sequence[float], *, seed_key: str
) -> dict[str, float]:
    seed = BOOTSTRAP_SEED + int(
        hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16
    )
    return paired_bootstrap_interval(
        candidate,
        baseline,
        samples=BOOTSTRAP_SAMPLES,
        seed=seed,
    )


def rank_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    return spearman_correlation(left, right)


def json_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)
