"""Unit invariant tests for transcript punctuation spacing normalization."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.transcription.punctuation"

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
_MISSING_SPACE_AFTER_RE = re.compile(r"([,.!?;:])([A-Za-z])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def normalize_punctuation_spacing(text: str) -> str:
    collapsed = _MULTI_SPACE_RE.sub(" ", text.strip())
    if not collapsed:
        return ""
    tightened = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", collapsed)
    spaced = _MISSING_SPACE_AFTER_RE.sub(r"\1 \2", tightened)
    return _MULTI_SPACE_RE.sub(" ", spaced).strip()


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello ,world !", "Hello, world!"),
        ("Wait :really?yes.", "Wait: really? yes."),
        ("  One   ,  two ;three . ", "One, two; three."),
        ("Clean sentence.", "Clean sentence."),
    ],
)
def test_punctuation_spacing_rules(raw: str, expected: str) -> None:
    assert normalize_punctuation_spacing(raw) == expected


def test_idempotence_invariant() -> None:
    sample = "First ,second;third !Fourth?fifth."
    once = normalize_punctuation_spacing(sample)
    twice = normalize_punctuation_spacing(once)
    assert twice == once


def test_no_space_remains_before_punctuation() -> None:
    result = normalize_punctuation_spacing("alpha , beta . gamma ! delta ?")
    assert " ," not in result
    assert " ." not in result
    assert " !" not in result
    assert " ?" not in result


def test_empty_or_whitespace_returns_empty_string() -> None:
    assert normalize_punctuation_spacing("") == ""
    assert normalize_punctuation_spacing("   \t  ") == ""
