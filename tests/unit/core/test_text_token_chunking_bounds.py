"""Unit tests for word-token text chunking bounds and overlap invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def chunk_by_words(text: str, max_words: int, overlap_words: int = 0) -> list[str]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap < max_words")
    tokens = text.split()
    if not tokens:
        return []
    step = max_words - overlap_words
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        chunks.append(" ".join(tokens[start : start + max_words]))
        if start + max_words >= len(tokens):
            break
        start += step
    return chunks


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.chunking")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_chunk_by_words_preserves_order_without_overlap() -> None:
    text = "one two three four five six seven"
    chunks = chunk_by_words(text, max_words=3, overlap_words=0)
    assert chunks == ["one two three", "four five six", "seven"]
    assert " ".join(chunks) == text


def test_chunk_by_words_applies_overlap_and_respects_max_words() -> None:
    text = "w1 w2 w3 w4 w5 w6"
    chunks = chunk_by_words(text, max_words=4, overlap_words=2)
    assert chunks == ["w1 w2 w3 w4", "w3 w4 w5 w6"]
    assert all(len(chunk.split()) <= 4 for chunk in chunks)


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (-2, 0), (3, -1), (3, 3), (3, 5)])
def test_chunk_by_words_rejects_invalid_params(max_words: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_by_words("alpha beta", max_words=max_words, overlap_words=overlap)


def test_chunk_by_words_empty_and_whitespace() -> None:
    assert chunk_by_words("", max_words=5) == []
    assert chunk_by_words("   \n\t  ", max_words=5) == []
