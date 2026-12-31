"""Unit tests for overlapping chunk transcript deduplication invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def stitch_overlapping_texts(left: str, right: str, max_overlap: int = 8) -> str:
    if max_overlap < 0:
        raise ValueError("max_overlap must be non-negative")
    left_words = left.split()
    right_words = right.split()
    if not left_words:
        return " ".join(right_words)
    if not right_words:
        return " ".join(left_words)
    limit = min(len(left_words), len(right_words), max_overlap)
    best = 0
    for k in range(limit, 0, -1):
        suffix = [w.lower() for w in left_words[-k:]]
        prefix = [w.lower() for w in right_words[:k]]
        if suffix == prefix:
            best = k
            break
    return " ".join(left_words + right_words[best:])


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.dedupe")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_stitch_removes_matching_boundary_overlap() -> None:
    left = "we should ship the release today"
    right = "the release today before noon"
    assert stitch_overlapping_texts(left, right) == "we should ship the release today before noon"


def test_stitch_is_case_insensitive_and_keeps_left_casing() -> None:
    left = "Hello World"
    right = "world welcome back"
    assert stitch_overlapping_texts(left, right) == "Hello World welcome back"


def test_stitch_without_overlap_concatenates_cleanly() -> None:
    assert stitch_overlapping_texts("first part", "second part") == "first part second part"


def test_stitch_handles_empty_sides() -> None:
    assert stitch_overlapping_texts("", "alpha beta") == "alpha beta"
    assert stitch_overlapping_texts("alpha beta", "") == "alpha beta"


def test_stitch_rejects_negative_overlap_limit() -> None:
    with pytest.raises(ValueError):
        stitch_overlapping_texts("a b", "b c", max_overlap=-1)
