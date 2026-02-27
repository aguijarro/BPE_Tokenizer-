"""Filesystem-based persistence for the trained tokenizer.

Saves and loads tokenizer.json (Hugging Face–compatible format). The same file
can be loaded with the tokenizers library or with transformers via
PreTrainedTokenizerFast.from_pretrained(tokenizer_dir).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Tuple

from tokenizers import Tokenizer


TOKENIZER_FILENAME = "tokenizer.json"


class FilesystemTokenizerRepository:
    """Stores the tokenizer as tokenizer.json under base_dir (HF-compatible)."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._path = self._base_dir / TOKENIZER_FILENAME

    def save_tokenizer(self, tokenizer: Any) -> None:
        """Persist the tokenizer as tokenizer.json (Hugging Face–compatible)."""
        self._base_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(self._path))

    def load_tokenizer(self) -> Tokenizer:
        """Load the tokenizer from tokenizer.json."""
        return Tokenizer.from_file(str(self._path))

    def save_vocabulary(self, tokens: Sequence[str]) -> None:
        raise NotImplementedError("Use save_tokenizer for the full tokenizer.")

    def load_vocabulary(self) -> Sequence[str]:
        raise NotImplementedError("Use load_tokenizer and read vocab from it.")

    def save_merge_rules(self, merges: Sequence[Tuple[str, str]]) -> None:
        raise NotImplementedError("Use save_tokenizer for the full tokenizer.")

    def load_merge_rules(self) -> Sequence[Tuple[str, str]]:
        raise NotImplementedError("Use load_tokenizer and read merges from it.")
