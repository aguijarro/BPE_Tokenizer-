"""Evaluate a trained tokenizer on a stream of text samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class TokenizerMetrics:
    """Metrics for tokenizer evaluation on a single split."""

    vocabulary_size: int
    tokenization_consistency: float  # 0–1, fraction of samples with deterministic encoding
    avg_tokens_per_sentence: float
    compression_ratio: float  # chars per token (higher = more compression)
    num_sentences: int
    total_chars: int
    total_tokens: int


def evaluate_tokenizer(tokenizer: Any, text_iter: Iterable[str]) -> TokenizerMetrics:
    """Compute metrics for the tokenizer on the given text samples."""
    vocab_size = tokenizer.get_vocab_size()
    texts = []
    encodings = []
    for text in text_iter:
        enc = tokenizer.encode(text)
        texts.append(text)
        encodings.append(enc)

    if not texts:
        return TokenizerMetrics(
            vocabulary_size=vocab_size,
            tokenization_consistency=1.0,
            avg_tokens_per_sentence=0.0,
            compression_ratio=0.0,
            num_sentences=0,
            total_chars=0,
            total_tokens=0,
        )

    total_chars = sum(len(t) for t in texts)
    total_tokens = sum(len(e.ids) for e in encodings)
    n = len(texts)

    # Consistency: encode each text again and check ids match
    consistent = 0
    for text, first_enc in zip(texts, encodings):
        second_enc = tokenizer.encode(text)
        if first_enc.ids == second_enc.ids:
            consistent += 1
    consistency = consistent / n

    return TokenizerMetrics(
        vocabulary_size=vocab_size,
        tokenization_consistency=consistency,
        avg_tokens_per_sentence=total_tokens / n,
        compression_ratio=total_chars / total_tokens if total_tokens else 0.0,
        num_sentences=n,
        total_chars=total_chars,
        total_tokens=total_tokens,
    )
