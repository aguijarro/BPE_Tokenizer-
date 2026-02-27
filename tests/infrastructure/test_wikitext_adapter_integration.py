"""Integration tests for WikiText adapter: cleaning and deduplication on a small dataset."""

import pytest

from datasets import Dataset

from src.infrastructure.adapters.wikitext_dataset_adapter import WikiTextDatasetAdapter


def _small_dataset():
    """Small in-memory dataset with duplicates, <unk>, and messy whitespace."""
    return Dataset.from_dict({
        "text": [
            "First paragraph here.",
            "First paragraph here.",   # exact duplicate
            "  leading and trailing  ",
            "Text with <unk> token in the middle.",
            "Multiple   spaces   and\n\nnewlines.",
            "First paragraph here.",   # duplicate again
            "",                         # empty -> dropped
            "   ",                      # whitespace only -> dropped
            "Text with <unk> token in the middle.",  # duplicate after cleaning
        ]
    })


def test_adapter_cleans_and_deduplicates():
    """Running the adapter on a small dataset yields cleaned, deduplicated text."""
    adapter = WikiTextDatasetAdapter(dataset=_small_dataset())
    result = list(adapter.iter_training_text())

    # No <unk> in any yielded text
    assert all("<unk>" not in t for t in result), "cleaning should remove <unk>"

    # No duplicates
    assert len(result) == len(set(result)), "output should be deduplicated"

    # Whitespace normalized: no leading/trailing, no multiple spaces/newlines
    for t in result:
        assert t == t.strip(), f"no leading/trailing whitespace: {t!r}"
        assert "  " not in t, f"no double spaces: {t!r}"
        assert "\n" not in t, f"newlines collapsed to space: {t!r}"

    # Expected content after clean + dedup (5 unique non-empty cleaned texts)
    expected_content = {
        "First paragraph here.",
        "leading and trailing",
        "Text with token in the middle.",
        "Multiple spaces and newlines.",
    }
    assert set(result) == expected_content, f"got {set(result)}"


def test_adapter_dedup_reduces_count():
    """Raw dataset has 9 rows; after empty removal and dedup we get fewer."""
    adapter = WikiTextDatasetAdapter(dataset=_small_dataset())
    result = list(adapter.iter_training_text())
    raw_non_empty = sum(
        1 for t in _small_dataset()["text"]
        if t and t.strip()
    )
    assert len(result) < raw_non_empty, "deduplication should reduce count"
