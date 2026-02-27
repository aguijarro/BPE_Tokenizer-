"""CLI entrypoint for training the custom BPE tokenizer on WikiText-2."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.application.services.bpe_training_service import BPETrainingService
from src.infrastructure.adapters.filesystem_tokenizer_repository import (
    FilesystemTokenizerRepository,
)
from src.infrastructure.adapters.wikitext_dataset_adapter import WikiTextDatasetAdapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a custom BPE tokenizer on WikiText-2 (cleaned, deduplicated).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=30_000,
        help="Target vocabulary size for the BPE tokenizer.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency before merges are considered.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/tokenizer"),
        help="Directory where tokenizer.json will be saved.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    dataset = WikiTextDatasetAdapter()
    repo = FilesystemTokenizerRepository(args.output_dir)
    service = BPETrainingService(dataset_port=dataset, tokenizer_repo=repo)

    print(f"Training BPE tokenizer (vocab_size={args.vocab_size}, min_frequency={args.min_frequency})...")
    service.train(vocab_size=args.vocab_size, min_frequency=args.min_frequency)
    print(f"Tokenizer saved to {args.output_dir / 'tokenizer.json'}")


if __name__ == "__main__":
    main()
