"""Corpus, provenance, checkpoint, and merge helpers for semantic shards."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from experiments.multiprompt_utils import (
    estimator_provenance_defaults,
    file_sha256,
    token_ids_sha256,
)
from experiments.semantic_eval_utils import sha256_json
from experiments.single_jacobian_utils import ESTIMATOR_VERSION
from jlens.lens import JacobianLens

SOURCE_LAYERS = [12, 24, 34]
TARGET_LAYER = 35


def validate_semantic_corpus(
    path: Path,
    tokenizer: Any,
    *,
    tokenizer_sha256: str,
    evaluation_protocol_sha256: str,
) -> dict[str, Any]:
    corpus = json.loads(path.read_text(encoding="utf-8"))
    if corpus["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("semantic corpus tokenizer fingerprint mismatch")
    if corpus["evaluation_protocol_sha256"] != evaluation_protocol_sha256:
        raise ValueError("semantic corpus evaluation protocol mismatch")
    if len(corpus["prompts"]) != 100:
        raise ValueError("semantic corpus must contain 100 prompts")
    expected_shards = {
        f"shard-{shard_id:02d}": [
            f"wikitext-{index:03d}"
            for index in range(shard_id * 25 + 1, shard_id * 25 + 26)
        ]
        for shard_id in range(4)
    }
    if corpus["shards"] != expected_shards:
        raise ValueError("semantic corpus shard membership changed")
    if len({entry["source_record_index"] for entry in corpus["prompts"]}) != 100:
        raise ValueError("semantic corpus reuses a source record")
    seen: set[tuple[int, ...]] = set()
    for index, entry in enumerate(corpus["prompts"]):
        expected_id = f"wikitext-{index + 1:03d}"
        expected_shard = index // 25
        if entry["prompt_id"] != expected_id or entry["shard_id"] != expected_shard:
            raise ValueError("semantic corpus prompt order or shard ID changed")
        token_ids = tokenizer(
            entry["raw_text"], return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()
        fragments = [
            tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ]
        if token_ids != entry["token_ids"]:
            raise ValueError(f"retokenization mismatch for {entry['prompt_id']}")
        if fragments != entry["decoded_fragments"]:
            raise ValueError(f"fragment mismatch for {entry['prompt_id']}")
        if len(token_ids) != 45 or entry["token_count"] != 45:
            raise ValueError(f"{entry['prompt_id']} is not exactly 45 tokens")
        if hashlib.sha256(entry["raw_text"].encode()).hexdigest() != entry[
            "raw_text_sha256"
        ]:
            raise ValueError(f"raw hash mismatch for {entry['prompt_id']}")
        if token_ids_sha256(token_ids) != entry["token_ids_sha256"]:
            raise ValueError(f"token hash mismatch for {entry['prompt_id']}")
        token_tuple = tuple(token_ids)
        if token_tuple in seen:
            raise ValueError("duplicate semantic token window")
        seen.add(token_tuple)
    definition = {
        "dataset": corpus["dataset"],
        "tokenizer_sha256": corpus["tokenizer_sha256"],
        "evaluation_protocol_sha256": corpus["evaluation_protocol_sha256"],
        "extraction_algorithm": corpus["extraction_algorithm"],
        "tokenizer_policy": corpus["tokenizer_policy"],
        "shards": corpus["shards"],
        "prompts": corpus["prompts"],
    }
    if sha256_json(definition) != corpus["corpus_definition_sha256"]:
        raise ValueError("semantic corpus definition hash mismatch")
    return corpus


def build_semantic_common_provenance(
    *,
    model_path: Path,
    fingerprints: dict[str, Any],
    corpus_path: Path,
    corpus: dict[str, Any],
    git_commit: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": "qwen3_4b_wikitext100_semantic_lens",
        "model_id_or_path": str(model_path),
        "model_files_sha256": fingerprints["model"]["sha256"],
        "tokenizer_sha256": fingerprints["tokenizer"]["sha256"],
        "dataset_name": corpus["dataset"]["name"],
        "dataset_config": corpus["dataset"]["config"],
        "dataset_split": corpus["dataset"]["split"],
        "dataset_revision": corpus["dataset"]["revision"],
        "selection_seed": corpus["dataset"]["selection_seed"],
        "corpus_path": str(corpus_path),
        "corpus_file_sha256": file_sha256(corpus_path),
        "corpus_definition_sha256": corpus["corpus_definition_sha256"],
        "evaluation_protocol_sha256": corpus["evaluation_protocol_sha256"],
        "prompt_ids": [entry["prompt_id"] for entry in corpus["prompts"]],
        "prompt_token_ids_sha256": [
            entry["token_ids_sha256"] for entry in corpus["prompts"]
        ],
        "prompt_token_ids": [entry["token_ids"] for entry in corpus["prompts"]],
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "git_commit": git_commit,
        **estimator_provenance_defaults(),
    }


def semantic_shard_provenance(
    common: dict[str, Any], corpus: dict[str, Any], shard_id: int
) -> dict[str, Any]:
    if shard_id not in range(4):
        raise ValueError("semantic shard ID must be 0..3")
    prompt_indices = list(range(shard_id * 25, shard_id * 25 + 25))
    prompt_ids = [common["prompt_ids"][index] for index in prompt_indices]
    if prompt_ids != corpus["shards"][f"shard-{shard_id:02d}"]:
        raise ValueError("semantic shard membership differs from corpus")
    return {
        **copy.deepcopy(common),
        "artifact_role": "semantic_shard",
        "shard_id": shard_id,
        "shard_prompt_indices": prompt_indices,
        "shard_prompt_ids": prompt_ids,
    }


def cumulative_semantic_provenance(
    common: dict[str, Any], corpus: dict[str, Any], shard_ids: list[int]
) -> dict[str, Any]:
    if shard_ids != list(range(len(shard_ids))) or not shard_ids:
        raise ValueError("cumulative semantic shards must be the prefix 0..k")
    prompt_indices = [
        index
        for shard_id in shard_ids
        for index in range(shard_id * 25, shard_id * 25 + 25)
    ]
    prompt_ids = [common["prompt_ids"][index] for index in prompt_indices]
    expected_ids = [
        prompt_id
        for shard_id in shard_ids
        for prompt_id in corpus["shards"][f"shard-{shard_id:02d}"]
    ]
    if prompt_ids != expected_ids:
        raise ValueError("cumulative prompt membership differs from corpus")
    return {
        **copy.deepcopy(common),
        "artifact_role": "semantic_cumulative",
        "included_shard_ids": shard_ids,
        "included_prompt_indices": prompt_indices,
        "included_prompt_ids": prompt_ids,
        "n_prompts": len(prompt_indices),
    }


def load_semantic_shard_checkpoint(
    checkpoint_path: Path,
    *,
    expected_provenance: dict[str, Any] | None,
) -> JacobianLens:
    if expected_provenance is None:
        raise ValueError("semantic checkpoint loading requires provenance")
    sidecar = Path(f"{checkpoint_path}.provenance.json")
    if not sidecar.exists():
        raise ValueError("semantic checkpoint provenance sidecar is missing")
    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    if recorded != expected_provenance:
        raise ValueError("semantic checkpoint provenance mismatch")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        state["n_done"] != 25
        or state["next_idx"] != 25
        or state["source_layers"] != SOURCE_LAYERS
        or state["target_layer"] != TARGET_LAYER
        or state["skip_first"] != 16
    ):
        raise ValueError("semantic checkpoint state is incomplete or misconfigured")
    matrices = {
        layer: state["jacobian_sum"][layer].float() / state["n_done"]
        for layer in SOURCE_LAYERS
    }
    return JacobianLens(
        matrices,
        n_prompts=state["n_done"],
        d_model=matrices[SOURCE_LAYERS[0]].shape[0],
        provenance=copy.deepcopy(expected_provenance),
    )


def merge_semantic_shards(
    shards: list[JacobianLens],
    *,
    common_provenance: dict[str, Any] | None,
    corpus: dict[str, Any],
    shard_ids: list[int],
) -> JacobianLens:
    if common_provenance is None:
        raise ValueError("semantic merge requires common provenance")
    if len(shards) != len(shard_ids) or not shards:
        raise ValueError("semantic shards and IDs must be non-empty and aligned")
    if shard_ids != list(range(len(shard_ids))):
        raise ValueError("semantic convergence merge requires prefix shards")
    for lens, shard_id in zip(shards, shard_ids, strict=True):
        expected = semantic_shard_provenance(common_provenance, corpus, shard_id)
        if lens.provenance != expected:
            differing = sorted(
                key
                for key in set(expected) | set(lens.provenance or {})
                if (lens.provenance or {}).get(key) != expected.get(key)
            )
            raise ValueError(f"semantic shard provenance mismatch: {differing}")
        if lens.n_prompts != 25 or lens.source_layers != SOURCE_LAYERS:
            raise ValueError("semantic shard shape/prompt count mismatch")
    merged = JacobianLens.merge(shards)
    merged.provenance = cumulative_semantic_provenance(
        common_provenance, corpus, shard_ids
    )
    return merged


def estimator_version() -> str:
    return ESTIMATOR_VERSION
