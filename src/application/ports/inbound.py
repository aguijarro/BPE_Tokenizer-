"""Inbound ports (primary/driver side) for the BPE tokenizer application.

These are the interfaces that the CLI or any other UI layer will call.
"""

from __future__ import annotations

from typing import Iterable, Protocol


class TrainBPEUseCase(Protocol):
    """Boundary for training a BPE tokenizer."""

    def train(self, *, vocab_size: int, min_frequency: int = 2) -> None:
        """Train a tokenizer up to a target vocabulary size."""


class TokenizeTextUseCase(Protocol):
    """Boundary for tokenizing text with an already-trained tokenizer."""

    def tokenize(self, text: str) -> Iterable[int]:
        """Tokenize a piece of text into token IDs."""

