"""Vocabulary entity: holds token-to-id and id-to-token mappings."""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Vocabulary:
    """Maps tokens to integer IDs and vice versa.

    Used by the tokenizer for encoding (text -> ids) and decoding (ids -> text).
    """

    token_to_id: Dict[str, int] = field(default_factory=dict)
    id_to_token: Dict[int, str] = field(default_factory=dict)
    special_tokens: List[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        """Return the vocabulary size."""
        return len(self.token_to_id)

    def add_token(self, token: str, token_id: int | None = None) -> int:
        """Add a token and return its ID. If token_id is None, use next available."""
        if token in self.token_to_id:
            return self.token_to_id[token]
        if token_id is None:
            token_id = self.size
        self.token_to_id[token] = token_id
        self.id_to_token[token_id] = token
        return token_id

    def get_id(self, token: str) -> int | None:
        """Return the ID for a token, or None if not in vocabulary."""
        return self.token_to_id.get(token)

    def get_token(self, token_id: int) -> str | None:
        """Return the token for an ID, or None if not in vocabulary."""
        return self.id_to_token.get(token_id)
