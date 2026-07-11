import copy
import hashlib
import json

import pytest
import torch

import jlens
from experiments.multiprompt_utils import token_ids_sha256
from experiments.semantic_eval_utils import sha256_json
from experiments.semantic_fit_utils import (
    SOURCE_LAYERS,
    cumulative_semantic_provenance,
    load_semantic_shard_checkpoint,
    merge_semantic_shards,
    semantic_shard_provenance,
    validate_semantic_corpus,
)
from jlens.lens import JacobianLens
from tests.tiny import TinyDecoder


class _CompatTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text, **kwargs):
        kwargs.pop("add_special_tokens", None)
        return self.tokenizer(text, **kwargs)

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, **kwargs)


def _corpus(tokenizer):
    prompts = []
    for index in range(100):
        text = f"{index:04d}" + chr(65 + index % 26) * 40
        token_ids = tokenizer(text).input_ids[0].tolist()
        prompts.append(
            {
                "prompt_id": f"wikitext-{index + 1:03d}",
                "source_record_index": index,
                "raw_text": text,
                "token_ids": token_ids,
                "decoded_fragments": [tokenizer.decode([value]) for value in token_ids],
                "token_count": 45,
                "raw_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "token_ids_sha256": token_ids_sha256(token_ids),
                "shard_id": index // 25,
            }
        )
    corpus = {
        "dataset": {
            "name": "dataset",
            "config": "raw",
            "split": "train",
            "revision": "r1",
            "selection_seed": 1,
        },
        "tokenizer_sha256": "a" * 64,
        "evaluation_protocol_sha256": "b" * 64,
        "extraction_algorithm": {"version": "test"},
        "tokenizer_policy": {"required_token_count": 45},
        "shards": {
            f"shard-{shard_id:02d}": [
                f"wikitext-{index:03d}"
                for index in range(shard_id * 25 + 1, shard_id * 25 + 26)
            ]
            for shard_id in range(4)
        },
        "prompts": prompts,
    }
    corpus["corpus_definition_sha256"] = sha256_json(
        {
            "dataset": corpus["dataset"],
            "tokenizer_sha256": corpus["tokenizer_sha256"],
            "evaluation_protocol_sha256": corpus["evaluation_protocol_sha256"],
            "extraction_algorithm": corpus["extraction_algorithm"],
            "tokenizer_policy": corpus["tokenizer_policy"],
            "shards": corpus["shards"],
            "prompts": corpus["prompts"],
        }
    )
    return corpus


def _common(corpus):
    return {
        "model_files_sha256": "c" * 64,
        "tokenizer_sha256": "a" * 64,
        "dataset_revision": "r1",
        "corpus_definition_sha256": corpus["corpus_definition_sha256"],
        "prompt_ids": [entry["prompt_id"] for entry in corpus["prompts"]],
        "prompt_token_ids": [entry["token_ids"] for entry in corpus["prompts"]],
        "source_layers": SOURCE_LAYERS,
        "target_layer": 35,
        "dim_batch": 4,
        "target_reduction": "sum",
    }


def test_semantic_corpus_retokenization_and_definition_hash(tmp_path):
    model = TinyDecoder(n_layers=6, d_model=8)
    tokenizer = _CompatTokenizer(model.tokenizer)
    corpus = _corpus(tokenizer)
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus), encoding="utf-8")
    loaded = validate_semantic_corpus(
        path,
        tokenizer,
        tokenizer_sha256="a" * 64,
        evaluation_protocol_sha256="b" * 64,
    )
    assert loaded["corpus_definition_sha256"] == corpus["corpus_definition_sha256"]

    corpus["prompts"][0]["token_ids"][0] = -1
    path.write_text(json.dumps(corpus), encoding="utf-8")
    with pytest.raises(ValueError, match="retokenization mismatch"):
        validate_semantic_corpus(
            path,
            tokenizer,
            tokenizer_sha256="a" * 64,
            evaluation_protocol_sha256="b" * 64,
        )


def test_semantic_prefix_merge_and_provenance_rejection():
    model = TinyDecoder(n_layers=6, d_model=8)
    corpus = _corpus(_CompatTokenizer(model.tokenizer))
    common = _common(corpus)
    shards = []
    for shard_id in range(2):
        matrices = {layer: torch.randn(8, 8) for layer in SOURCE_LAYERS}
        shards.append(
            JacobianLens(
                matrices,
                n_prompts=25,
                d_model=8,
                provenance=semantic_shard_provenance(common, corpus, shard_id),
            )
        )
    merged = merge_semantic_shards(
        shards,
        common_provenance=common,
        corpus=corpus,
        shard_ids=[0, 1],
    )
    assert merged.n_prompts == 50
    assert merged.provenance == cumulative_semantic_provenance(
        common, corpus, [0, 1]
    )
    expected = (shards[0].jacobians[12] + shards[1].jacobians[12]) / 2
    assert torch.allclose(merged.jacobians[12], expected, atol=1e-6, rtol=0)

    with pytest.raises(ValueError, match="requires common provenance"):
        merge_semantic_shards(
            shards, common_provenance=None, corpus=corpus, shard_ids=[0, 1]
        )
    for field, wrong in (
        ("model_files_sha256", "0" * 64),
        ("tokenizer_sha256", "0" * 64),
        ("dataset_revision", "wrong"),
        ("corpus_definition_sha256", "0" * 64),
        ("target_layer", 34),
        ("source_layers", [24, 34]),
        ("dim_batch", 2),
        ("target_reduction", "mean"),
    ):
        bad = JacobianLens(
            shards[0].jacobians,
            n_prompts=25,
            d_model=8,
            provenance={**copy.deepcopy(shards[0].provenance), field: wrong},
        )
        with pytest.raises(ValueError, match="provenance mismatch"):
            merge_semantic_shards(
                [bad, shards[1]],
                common_provenance=common,
                corpus=corpus,
                shard_ids=[0, 1],
            )


def test_semantic_checkpoint_load_requires_provenance(tmp_path):
    model = TinyDecoder(n_layers=6, d_model=8)
    corpus = _corpus(_CompatTokenizer(model.tokenizer))
    common = _common(corpus)
    provenance = semantic_shard_provenance(common, corpus, 0)
    checkpoint = tmp_path / "shard.pt"
    torch.save(
        {
            "jacobian_sum": {
                layer: torch.randn(8, 8) * 25 for layer in SOURCE_LAYERS
            },
            "n_done": 25,
            "next_idx": 25,
            "source_layers": SOURCE_LAYERS,
            "target_layer": 35,
            "skip_first": 16,
        },
        checkpoint,
    )
    (tmp_path / "shard.pt.provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    lens = load_semantic_shard_checkpoint(
        checkpoint, expected_provenance=provenance
    )
    assert lens.n_prompts == 25
    with pytest.raises(ValueError, match="requires provenance"):
        load_semantic_shard_checkpoint(checkpoint, expected_provenance=None)


def test_fit_can_fail_instead_of_skip_invalid_prompt():
    model = TinyDecoder(n_layers=4, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(ValueError):
        jlens.fit(
            model,
            ["x"],
            source_layers=[2],
            target_layer=3,
            dim_batch=4,
            skip_first=16,
            skip_invalid_prompts=False,
        )
