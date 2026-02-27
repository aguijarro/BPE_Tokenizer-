"""Merge rule entity: represents a BPE merge (pair -> merged token)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MergeRule:
    """A single BPE merge: merge (left, right) into one token.

    Order of application is determined by rank (lower = applied first).
    """

    left: str
    right: str
    merged: str
    rank: int

    def __str__(self) -> str:
        return f"{self.left} + {self.right} -> {self.merged} (rank={self.rank})"
