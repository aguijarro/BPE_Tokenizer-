"""Outbound ports (secondary/driven side) for the BPE tokenizer application.

These abstract over external systems such as datasets and persistence layers.
"""

from __future__ import annotations

from typing import Any, Iterable, Protocol, Sequence, Tuple


class WikiTextDatasetPort(Protocol):
    """Access to the WikiText-2 training corpus (or equivalent)."""

    def iter_training_text(self) -> Iterable[str]:
        """Yield raw text samples for training the BPE tokenizer."""


class TokenizerRepositoryPort(Protocol):
    """Persistence abstraction for the trained tokenizer (e.g. tokenizer.json)."""

    def save_tokenizer(self, tokenizer: Any) -> None:
        """Persist the tokenizer to durable storage."""

    def load_tokenizer(self) -> Any:
        """Load a previously persisted tokenizer."""


class VocabularyRepositoryPort(Protocol):
    """Persistence abstraction for the learned vocabulary."""

    def save_vocabulary(self, tokens: Sequence[str]) -> None:
        """Persist the list of tokens to durable storage."""

    def load_vocabulary(self) -> Sequence[str]:
        """Load a previously persisted vocabulary."""


class MergeRulesRepositoryPort(Protocol):
    """Persistence abstraction for the learned BPE merge rules."""

    def save_merge_rules(self, merges: Sequence[Tuple[str, str]]) -> None:
        """Persist the ordered list of merge rules."""

    def load_merge_rules(self) -> Sequence[Tuple[str, str]]:
        """Load previously persisted merge rules."""

