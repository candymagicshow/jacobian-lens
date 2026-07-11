"""Freeze 100 deterministic non-overlapping WikiText-103 Qwen windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi

from experiments.multiprompt_utils import token_ids_sha256
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    _load_tokenizer,
    _model_fingerprints,
    _resolve_model_path,
)

DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_SPLIT = "train"
SELECTION_SEED = 20260711
WINDOW_TOKENS = 45
OVERLAP_NGRAM = 8


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument(
        "--evaluation-manifest",
        type=Path,
        default=Path("data/evaluations/qwen3_4b_semantic_sanity.json"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/baseline/wikitext_100_equal_length_prompts.json"),
    )
    parser.add_argument("--dataset-revision")
    return parser.parse_args()


def _ngrams(token_ids: list[int], n: int) -> set[tuple[int, ...]]:
    return {
        tuple(token_ids[index : index + n])
        for index in range(max(0, len(token_ids) - n + 1))
    }


def _filter_reason(
    raw_text: str,
    token_ids: list[int],
    *,
    evaluation_texts: set[str],
    evaluation_token_sequences: set[tuple[int, ...]],
    evaluation_ngrams: set[tuple[int, ...]],
) -> str | None:
    stripped = raw_text.strip()
    if not stripped:
        return "empty"
    if not (
        raw_text[0].isspace()
        or raw_text[0].isupper()
        or raw_text[0].isdigit()
        or raw_text[0] in {'"', "'", "("}
    ):
        return "midword_or_lowercase_fragment_start"
    if "```" in raw_text or "~~~" in raw_text:
        return "code_block"
    if "|" in raw_text or "\t" in raw_text:
        return "table_like"
    if "::" in raw_text or re.search(r"\b\w+\s*:\s*\w+\s*::", raw_text):
        return "analogy_format"
    if re.search(r"(?im)^\s*(q:|a:|question:|answer:|instruction:|user:|assistant:)", raw_text):
        return "qa_or_instruction"
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if len(lines) > 1 and all(
        re.match(r"^([-*+]\s+|\d+[.)]\s+)", line) for line in lines
    ):
        return "pure_list"
    alpha_fraction = sum(character.isalpha() for character in raw_text) / max(
        1, len(raw_text)
    )
    if alpha_fraction < 0.55:
        return "not_natural_prose"
    normalized = " ".join(stripped.split())
    if normalized in evaluation_texts:
        return "evaluation_raw_exact"
    token_tuple = tuple(token_ids)
    if token_tuple in evaluation_token_sequences:
        return "evaluation_token_exact"
    if _ngrams(token_ids, OVERLAP_NGRAM) & evaluation_ngrams:
        return "evaluation_8gram_overlap"
    return None


def freeze_corpus(
    *,
    model_path: Path,
    evaluation_manifest_path: Path,
    output_path: Path,
    dataset_revision: str | None,
) -> dict[str, Any]:
    revision = dataset_revision or HfApi().dataset_info(
        DATASET_ID, revision="main"
    ).sha
    tokenizer = _load_tokenizer(model_path, force_bos=False)
    fingerprints = _model_fingerprints(model_path)
    evaluation = json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
    evaluation_texts = {
        " ".join(item["raw_prompt"].strip().split()) for item in evaluation["items"]
    }
    evaluation_token_sequences = {
        tuple(item["token_ids"]) for item in evaluation["items"]
    }
    evaluation_ngrams: set[tuple[int, ...]] = set()
    for item in evaluation["items"]:
        evaluation_ngrams.update(_ngrams(item["token_ids"], OVERLAP_NGRAM))

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        streaming=True,
        revision=revision,
    )
    prompts: list[dict[str, Any]] = []
    seen_windows: set[tuple[int, ...]] = set()
    rejection_counts: dict[str, int] = {}
    records_scanned = 0
    for record_index, record in enumerate(dataset):
        records_scanned = record_index + 1
        document = record["text"]
        document_ids = tokenizer(
            document, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()
        if len(document_ids) < WINDOW_TOKENS:
            continue
        offset = int(
            hashlib.sha256(
                f"{SELECTION_SEED}:{record_index}".encode()
            ).hexdigest()[:8],
            16,
        ) % WINDOW_TOKENS
        selected_from_record = False
        for token_start in range(offset, len(document_ids) - WINDOW_TOKENS + 1, WINDOW_TOKENS):
            token_ids = document_ids[token_start : token_start + WINDOW_TOKENS]
            token_tuple = tuple(token_ids)
            if token_tuple in seen_windows:
                rejection_counts["duplicate_token_window"] = (
                    rejection_counts.get("duplicate_token_window", 0) + 1
                )
                continue
            raw_text = tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            retokenized = tokenizer(
                raw_text, return_tensors="pt", add_special_tokens=False
            ).input_ids[0].tolist()
            if retokenized != token_ids:
                rejection_counts["retokenization_boundary"] = (
                    rejection_counts.get("retokenization_boundary", 0) + 1
                )
                continue
            reason = _filter_reason(
                raw_text,
                token_ids,
                evaluation_texts=evaluation_texts,
                evaluation_token_sequences=evaluation_token_sequences,
                evaluation_ngrams=evaluation_ngrams,
            )
            if reason is not None:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                continue
            prompt_number = len(prompts) + 1
            shard_id = (prompt_number - 1) // 25
            prompts.append(
                {
                    "prompt_id": f"wikitext-{prompt_number:03d}",
                    "source_record_index": record_index,
                    "source_document_sha256": hashlib.sha256(
                        document.encode("utf-8")
                    ).hexdigest(),
                    "source_token_start": token_start,
                    "source_token_end_exclusive": token_start + WINDOW_TOKENS,
                    "raw_text": raw_text,
                    "token_ids": token_ids,
                    "decoded_fragments": [
                        tokenizer.decode(
                            [token_id],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                        for token_id in token_ids
                    ],
                    "token_count": WINDOW_TOKENS,
                    "raw_text_sha256": hashlib.sha256(
                        raw_text.encode("utf-8")
                    ).hexdigest(),
                    "token_ids_sha256": token_ids_sha256(token_ids),
                    "shard_id": shard_id,
                }
            )
            seen_windows.add(token_tuple)
            selected_from_record = True
            if len(prompts) == 100:
                break
            if selected_from_record:
                break
        if len(prompts) == 100:
            break
    if len(prompts) != 100:
        raise RuntimeError(f"only found {len(prompts)} eligible WikiText windows")

    corpus = {
        "schema_version": 1,
        "dataset": {
            "name": DATASET_ID,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "revision": revision,
            "selection_seed": SELECTION_SEED,
            "records_scanned": records_scanned,
        },
        "tokenizer_sha256": fingerprints["tokenizer"]["sha256"],
        "evaluation_protocol_sha256": evaluation["protocol_sha256"],
        "extraction_algorithm": {
            "version": "qwen45-nonoverlap-v1",
            "window_tokens": WINDOW_TOKENS,
            "document_offset": "sha256(seed:record_index) modulo 45",
            "stride_tokens": WINDOW_TOKENS,
            "max_windows_per_source_record": 1,
            "overlap_check_ngram_tokens": OVERLAP_NGRAM,
            "padding": False,
            "truncation": False,
            "filters": [
                "analogy format",
                "obvious QA/instruction",
                "code block",
                "table",
                "pure list",
                "low alphabetic prose",
                "evaluation raw/token/8-gram overlap",
                "duplicate token windows",
                "retokenization boundary mismatch",
            ],
        },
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
        "shards": {
            f"shard-{shard_id:02d}": [
                prompt["prompt_id"]
                for prompt in prompts
                if prompt["shard_id"] == shard_id
            ]
            for shard_id in range(4)
        },
        "rejection_counts_before_selection_completed": rejection_counts,
        "prompts": prompts,
    }
    corpus["corpus_definition_sha256"] = hashlib.sha256(
        json.dumps(
            {
                "dataset": corpus["dataset"],
                "tokenizer_sha256": corpus["tokenizer_sha256"],
                "evaluation_protocol_sha256": corpus["evaluation_protocol_sha256"],
                "extraction_algorithm": corpus["extraction_algorithm"],
                "tokenizer_policy": corpus["tokenizer_policy"],
                "shards": corpus["shards"],
                "prompts": prompts,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return corpus


def main() -> int:
    args = _parse_args()
    corpus = freeze_corpus(
        model_path=_resolve_model_path(args.model_path),
        evaluation_manifest_path=args.evaluation_manifest.expanduser().resolve(),
        output_path=args.output_path.expanduser().resolve(),
        dataset_revision=args.dataset_revision,
    )
    print(
        json.dumps(
            {
                "dataset": corpus["dataset"],
                "corpus_definition_sha256": corpus["corpus_definition_sha256"],
                "prompt_count": len(corpus["prompts"]),
                "shard_sizes": {
                    key: len(value) for key, value in corpus["shards"].items()
                },
                "rejection_counts": corpus[
                    "rejection_counts_before_selection_completed"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
