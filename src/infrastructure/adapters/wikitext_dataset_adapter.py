"""Adapter for loading the WikiText-2 dataset via Hugging Face datasets."""

from __future__ import annotations

from typing import Any, Iterable

from datasets import load_dataset

from src.domain.services.text_cleaning import normalize_training_text


WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_2_V1 = "wikitext-2-v1"


class WikiTextDatasetAdapter:
    """Loads WikiText-2 (wikitext-2-v1) and yields cleaned, deduplicated training text for BPE."""

    def __init__(
        self,
        repo: str = WIKITEXT_REPO,
        config: str = WIKITEXT_2_V1,
        split: str = "train",
        *,
        dataset: Any = None,
    ) -> None:
        self._repo = repo
        self._config = config
        self._split = split
        self._dataset = dataset

    def _ensure_loaded(self) -> None:
        if self._dataset is None:
            self._dataset = load_dataset(self._repo, self._config, split=self._split)

    def iter_training_text(self, *, dedup: bool = True) -> Iterable[str]:
        """Yield cleaned text samples. If dedup=True (default), yield each unique text once."""
        self._ensure_loaded()
        seen: set[str] | None = set() if dedup else None
        for row in self._dataset:
            raw = row.get("text", "")
            text = normalize_training_text(raw)
            if not text:
                continue
            if seen is not None:
                if text in seen:
                    continue
                seen.add(text)
            yield text

    def get_dataset(self):
        """Return the underlying Hugging Face dataset (for exploration)."""
        self._ensure_loaded()
        return self._dataset
