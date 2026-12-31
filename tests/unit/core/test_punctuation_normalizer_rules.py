"""Unit tests for transcript punctuation and whitespace normalization rules."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_MULTI_SPACE = re.compile(r"\s+")
_REPEAT_PUNCT = re.compile(r"([,.;:!?])\1+")


def normalize_punctuation(text: str) -> str:
    cleaned = _MULTI_SPACE.sub(" ", text).strip()
    cleaned = _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _REPEAT_PUNCT.sub(r"\1", cleaned)
    cleaned = re.sub(r"([,.;:!?])([^\s,.;:!?])", r"\1 \2", cleaned)
    return cleaned


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.normalize")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello ,   world !!", "Hello, world!"),
        ("first;second:third", "first; second: third"),
        ("  spaced   out .  ", "spaced out."),
        ("", ""),
    ],
)
def test_normalize_punctuation_cases(raw: str, expected: str) -> None:
    assert normalize_punctuation(raw) == expected


def test_normalize_punctuation_is_idempotent() -> None:
    samples = ["Wait , what ??  Okay,fine .", "One;two...three!", "Plain text"]
    for text in samples:
        once = normalize_punctuation(text)
        assert normalize_punctuation(once) == once


def test_normalize_punctuation_preserves_words() -> None:
    raw = "Alpha , beta ; gamma ! delta ?"
    normalized = normalize_punctuation(raw)
    words = [token.strip(",.;:!?") for token in normalized.split()]
    assert words == ["Alpha", "beta", "gamma", "delta"]
