"""Load the saved tokenizer and run encode/decode on text (demonstrates reuse)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.infrastructure.adapters.filesystem_tokenizer_repository import (
    FilesystemTokenizerRepository,
)

DEFAULT_TEXT = "The quick brown fox jumps over the lazy dog."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load tokenizer and encode/decode text (Hugging Face–compatible reload).",
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=DEFAULT_TEXT,
        help="Text to encode and decode (default: sample sentence).",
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

    text = args.text
    enc = tokenizer.encode(text)
    decoded = tokenizer.decode(enc.ids)

    print("Tokenizer loaded from:", args.tokenizer_dir / "tokenizer.json")
    print()
    print("Input:   ", repr(text))
    print("Tokens:  ", enc.tokens)
    print("Ids:     ", enc.ids[:20], "..." if len(enc.ids) > 20 else "")
    print("Decoded: ", repr(decoded))
    print("Roundtrip (exact):", decoded == text)
    if decoded != text:
        print("  (BPE decode often adds spaces between subwords; content is preserved.)")


if __name__ == "__main__":
    main()
