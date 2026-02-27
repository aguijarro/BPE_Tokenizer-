"""Tests for tokenizer evaluation metrics."""

from types import SimpleNamespace

import pytest

from src.application.services.tokenizer_evaluation import (
    TokenizerMetrics,
    evaluate_tokenizer,
)


def _mock_encoding(ids):
    return SimpleNamespace(ids=ids)


def _mock_tokenizer(vocab_size: int = 1000, deterministic: bool = True):
    """Minimal tokenizer-like object for testing."""

    def encode(text):
        # Simple deterministic encoding: one token per character (for testing)
        ids = [ord(c) % vocab_size for c in text] if text else []
        return _mock_encoding(ids)

    return SimpleNamespace(get_vocab_size=lambda: vocab_size, encode=encode)


def test_evaluate_tokenizer_metrics():
    """Evaluation returns correct structure and consistency when encoding is deterministic."""
    tokenizer = _mock_tokenizer(vocab_size=500)
    texts = ["hello", "world", "foo bar"]
    metrics = evaluate_tokenizer(tokenizer, texts)

    assert metrics.vocabulary_size == 500
    assert metrics.num_sentences == 3
    assert metrics.tokenization_consistency == 1.0
    assert metrics.total_chars == sum(len(t) for t in texts)
    assert metrics.total_tokens == sum(len(t) for t in texts)  # our mock: 1 token per char
    assert metrics.avg_tokens_per_sentence == metrics.total_tokens / 3
    if metrics.total_tokens:
        assert metrics.compression_ratio == metrics.total_chars / metrics.total_tokens


def test_evaluate_tokenizer_empty_iter():
    """Empty text stream yields zero counts and safe ratios."""
    tokenizer = _mock_tokenizer()
    metrics = evaluate_tokenizer(tokenizer, [])

    assert metrics.vocabulary_size == 1000
    assert metrics.num_sentences == 0
    assert metrics.total_chars == 0
    assert metrics.total_tokens == 0
    assert metrics.tokenization_consistency == 1.0
    assert metrics.avg_tokens_per_sentence == 0.0
    assert metrics.compression_ratio == 0.0
