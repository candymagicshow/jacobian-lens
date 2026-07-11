import hashlib
import json

import pytest
import torch

import jlens
from experiments.multiprompt_utils import (
    compare_lenses,
    fit_with_provenance,
    merge_experiment_lenses,
    ordered_fp32_mean,
    shard_provenance,
    token_ids_sha256,
    validate_frozen_corpus,
    validate_lens_equivalence,
)
from experiments.validate_multiprompt_load import validate_multiprompt_load
from jlens.lens import JacobianLens
from tests.tiny import TinyDecoder

SOURCE_LAYERS = [1, 3, 4]
TARGET_LAYER = 5


def _prompts() -> list[str]:
    return [character * 44 for character in "abcde"]


def _provenance() -> dict:
    return {
        "model_files_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64,
        "corpus_sha256": "c" * 64,
        "prompt_ids": [f"p{index}" for index in range(5)],
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "dim_batch": 4,
        "max_seq_len": 64,
        "skip_first": 16,
        "target_reduction": "sum",
        "source_reduction": "mean",
    }


def _model() -> TinyDecoder:
    model = TinyDecoder(n_layers=6, d_model=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _fit(model, prompts, provenance=None, checkpoint_path=None, resume=True):
    return fit_with_provenance(
        model,
        prompts,
        provenance=provenance or _provenance(),
        source_layers=SOURCE_LAYERS,
        target_layer=TARGET_LAYER,
        dim_batch=4,
        max_seq_len=64,
        skip_first=16,
        checkpoint_path=checkpoint_path,
        resume=resume,
    )


def test_equal_length_frozen_corpus_validation_and_token_rejection(tmp_path):
    model = _model()
    entries = []
    for index, text in enumerate(_prompts()):
        token_ids = model.tokenizer(text).input_ids[0].tolist()
        entries.append(
            {
                "prompt_id": f"p{index}",
                "raw_text": text,
                "token_ids": token_ids,
                "decoded_fragments": [
                    model.tokenizer.decode([token_id]) for token_id in token_ids
                ],
                "token_count": 45,
                "raw_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "token_ids_sha256": token_ids_sha256(token_ids),
            }
        )
    corpus = {
        "schema_version": 1,
        "tokenizer_policy": {
            "force_bos": False,
            "max_seq_len": 64,
            "skip_first": 16,
            "required_token_count": 45,
            "source_positions": list(range(16, 44)),
            "target_positions": list(range(16, 44)),
            "source_position_count": 28,
            "target_position_count": 28,
            "target_reduction": "sum",
            "source_reduction": "mean",
        },
        "prompts": entries,
    }
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus), encoding="utf-8")
    loaded, prompts, corpus_hash = validate_frozen_corpus(path, model.tokenizer)
    assert loaded == corpus
    assert prompts == _prompts()
    assert len(corpus_hash) == 64

    corpus["prompts"][0]["token_ids"][0] += 1
    path.write_text(json.dumps(corpus), encoding="utf-8")
    with pytest.raises(ValueError, match="retokenization mismatch"):
        validate_frozen_corpus(path, model.tokenizer)


def test_multi_prompt_explicit_mean_and_prompt_order():
    model = _model()
    prompts = _prompts()
    direct = _fit(model, prompts)
    per_prompt = [
        jlens.jacobian_for_prompt(
            model,
            prompt,
            source_layers=SOURCE_LAYERS,
            target_layer=TARGET_LAYER,
            dim_batch=4,
            max_seq_len=64,
            skip_first=16,
        )[0]
        for prompt in prompts
    ]
    explicit = JacobianLens(
        {
            layer: ordered_fp32_mean(
                [matrices[layer] for matrices in per_prompt], range(5)
            )
            for layer in SOURCE_LAYERS
        },
        n_prompts=5,
        d_model=8,
        provenance=_provenance(),
    )
    comparison = compare_lenses(explicit, direct, selected_dimensions=[0, 2, 5, 7])
    validate_lens_equivalence(
        comparison, relative_frobenius_limit=1e-7, cosine_minimum=0.9999999
    )
    reverse = ordered_fp32_mean(
        [matrices[1] for matrices in per_prompt], reversed(range(5))
    )
    assert torch.allclose(explicit.jacobians[1], reverse, atol=1e-7, rtol=0)


def test_checkpoint_resume_equivalence_and_provenance_rejection(tmp_path):
    model = _model()
    prompts = _prompts()
    direct = _fit(model, prompts)
    checkpoint = tmp_path / "resume.pt"
    partial = _fit(model, prompts[:2], checkpoint_path=checkpoint, resume=False)
    assert partial.n_prompts == 2
    resumed = _fit(model, prompts, checkpoint_path=checkpoint, resume=True)
    comparison = compare_lenses(resumed, direct, selected_dimensions=[0, 2, 5, 7])
    validate_lens_equivalence(
        comparison, relative_frobenius_limit=1e-7, cosine_minimum=0.9999999
    )

    wrong = {**_provenance(), "corpus_sha256": "0" * 64}
    with pytest.raises(ValueError, match="checkpoint provenance mismatch"):
        _fit(
            model,
            prompts,
            provenance=wrong,
            checkpoint_path=checkpoint,
            resume=True,
        )


def test_weighted_shard_merge_and_provenance_rejection():
    model = _model()
    prompts = _prompts()
    expected = _provenance()
    direct = _fit(model, prompts, provenance=expected)
    shard_a = _fit(
        model,
        prompts[:2],
        provenance=shard_provenance(expected, [0, 1]),
    )
    shard_b = _fit(
        model,
        prompts[2:],
        provenance=shard_provenance(expected, [2, 3, 4]),
    )
    merged = merge_experiment_lenses(
        [shard_a, shard_b], expected_provenance=expected
    )
    comparison = compare_lenses(merged, direct, selected_dimensions=[0, 2, 5, 7])
    validate_lens_equivalence(
        comparison, relative_frobenius_limit=1e-6, cosine_minimum=0.999999
    )

    with pytest.raises(ValueError, match="requires expected_provenance"):
        merge_experiment_lenses([shard_a, shard_b], expected_provenance=None)
    for field, wrong_value in (
        ("model_files_sha256", "0" * 64),
        ("tokenizer_sha256", "0" * 64),
        ("corpus_sha256", "0" * 64),
        ("target_layer", 4),
        ("source_layers", [1, 4]),
        ("dim_batch", 2),
        ("target_reduction", "mean"),
    ):
        bad = JacobianLens(
            shard_a.jacobians,
            n_prompts=shard_a.n_prompts,
            d_model=shard_a.d_model,
            provenance={**shard_a.provenance, field: wrong_value},
        )
        with pytest.raises(ValueError, match="provenance mismatch"):
            merge_experiment_lenses(
                [bad, shard_b], expected_provenance=expected
            )


def test_multiprompt_independent_load_round_trip(tmp_path):
    provenance = {
        **_provenance(),
        "source_layers": [12, 24, 34],
        "target_layer": 35,
    }
    matrices = {layer: torch.randn(8, 8) for layer in [12, 24, 34]}
    lens_path = tmp_path / "lens.pt"
    reference_path = tmp_path / "reference.pt"
    manifest_path = tmp_path / "manifest.json"
    JacobianLens(
        matrices, n_prompts=5, d_model=8, provenance=provenance
    ).save(str(lens_path))
    torch.save(
        {
            "jacobians": matrices,
            "n_prompts": 5,
            "provenance": provenance,
        },
        reference_path,
    )
    manifest_path.write_text(
        json.dumps({"provenance": provenance}), encoding="utf-8"
    )
    result = validate_multiprompt_load(lens_path, reference_path, manifest_path)
    assert result["metadata_preserved"]
    assert result["source_layers"] == [12, 24, 34]
    assert result["n_prompts"] == 5
    assert all(result["provenance_mismatch_rejections"].values())
