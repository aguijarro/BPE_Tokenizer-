"""CLI to evaluate a trained tokenizer on WikiText-2 validation and test splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.application.services.tokenizer_evaluation import (
    TokenizerMetrics,
    evaluate_tokenizer,
)
from src.infrastructure.adapters.filesystem_tokenizer_repository import (
    FilesystemTokenizerRepository,
)
from src.infrastructure.adapters.wikitext_dataset_adapter import WikiTextDatasetAdapter


def _print_metrics(split_name: str, m: TokenizerMetrics) -> None:
    print(f"\n  [{split_name}]")
    print(f"    Vocabulary size:        {m.vocabulary_size:,}")
    print(f"    Tokenization consistency: {m.tokenization_consistency:.2%}")
    print(f"    Avg tokens per sentence:   {m.avg_tokens_per_sentence:.2f}")
    print(f"    Compression ratio (chars/token): {m.compression_ratio:.2f}")
    print(f"    Sentences: {m.num_sentences:,}  |  Total chars: {m.total_chars:,}  |  Total tokens: {m.total_tokens:,}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained BPE tokenizer on WikiText-2 validation and test.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("output/tokenizer"),
        help="Directory containing tokenizer.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    repo = FilesystemTokenizerRepository(args.tokenizer_dir)
    tokenizer = repo.load_tokenizer()

    print("Tokenizer evaluation on WikiText-2")
    print("=" * 50)

    for split in ("validation", "test"):
        adapter = WikiTextDatasetAdapter(split=split)
        text_iter = adapter.iter_training_text(dedup=False)
        metrics = evaluate_tokenizer(tokenizer, text_iter)
        _print_metrics(split, metrics)

    print()


if __name__ == "__main__":
    main()
