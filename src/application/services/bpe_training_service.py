"""Application service for training a BPE tokenizer.

This service orchestrates:
- reading cleaned, deduplicated text from a dataset (outbound port),
- training a BPE tokenizer via Hugging Face tokenizers,
- persisting the tokenizer (outbound port).
"""

from __future__ import annotations

from dataclasses import dataclass

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

from src.application.ports.outbound import TokenizerRepositoryPort, WikiTextDatasetPort


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
DEFAULT_VOCAB_SIZE = 30_000


def _batch_iterator(text_iter, batch_size: int = 1000):
    """Yield batches of strings for train_from_iterator."""
    batch = []
    for text in text_iter:
        batch.append(text)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


@dataclass
class BPETrainingService:
    """High-level use case for training a BPE tokenizer with HF tokenizers."""

    dataset_port: WikiTextDatasetPort
    tokenizer_repo: TokenizerRepositoryPort

    def train(
        self,
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_frequency: int = 2,
        special_tokens: list[str] | None = None,
    ) -> None:
        """Train the BPE tokenizer on the dataset and persist it."""
        special_tokens = special_tokens or SPECIAL_TOKENS
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
        )
        text_iter = self.dataset_port.iter_training_text()
        tokenizer.train_from_iterator(_batch_iterator(text_iter), trainer=trainer)
        self.tokenizer_repo.save_tokenizer(tokenizer)
