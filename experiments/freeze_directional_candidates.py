"""Freeze dev/eval lexemes and behavior-only template candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.directional_diagnostic_utils import (
    build_candidate_prompts,
    build_directional_items,
    validate_directional_candidates,
    write_json,
)
from experiments.smoke_qwen4b import (
    MODEL_PATH_ENV,
    _load_tokenizer,
    _resolve_model_path,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help=f"local HuggingFace model directory (or set {MODEL_PATH_ENV})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/analogy/directional")
    )
    args = parser.parse_args()
    model_path = _resolve_model_path(args.model_path)
    tokenizer = _load_tokenizer(model_path, force_bos=False)
    benchmark = build_directional_items(tokenizer)
    prompts = build_candidate_prompts(tokenizer, benchmark)
    validation = validate_directional_candidates(benchmark, prompts, tokenizer)
    output_dir = args.output_dir.expanduser().resolve()
    write_json(output_dir / "directional_candidates.json", benchmark)
    write_json(output_dir / "directional_candidate_prompts.json", prompts)
    print(json.dumps(validation, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
