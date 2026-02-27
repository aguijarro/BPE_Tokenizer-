"""Pure text normalization for training data (no I/O, no side effects)."""

from __future__ import annotations

import re


def normalize_training_text(text: str) -> str:
    """Clean and normalize a single training text sample.

    - Strips leading/trailing whitespace.
    - Removes the special token <unk> (replaced by space to avoid joining words).
    - Collapses runs of whitespace (including newlines) to a single space.
    """
    if not text:
        return ""
    s = text.strip()
    s = s.replace("<unk>", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()
