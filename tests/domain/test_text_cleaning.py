"""Tests for training text normalization."""

import pytest

from src.domain.services.text_cleaning import normalize_training_text


def test_normalize_strips_whitespace():
    assert normalize_training_text("  hello  ") == "hello"
    assert normalize_training_text("\n\t x \n") == "x"


def test_normalize_removes_unk_token():
    assert normalize_training_text("hello <unk> world") == "hello world"
    assert normalize_training_text("<unk>") == ""


def test_normalize_collapses_whitespace():
    assert normalize_training_text("a   b\n\nc") == "a b c"
    assert normalize_training_text("x\ty\tz") == "x y z"


def test_normalize_empty():
    assert normalize_training_text("") == ""
    assert normalize_training_text("   ") == ""
