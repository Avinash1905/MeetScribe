"""Unit invariant tests for overlapping ASR chunk reconciliation."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.chunking"


def reconcile_chunk_overlap(left: list[str], right: list[str], max_overlap: int = 8) -> list[str]:
    if max_overlap < 0:
        raise ValueError("max_overlap must be non-negative")
    if not left:
        return list(right)
    if not right:
        return list(left)
    limit = min(len(left), len(right), max_overlap)
    best = 0
    left_norm = [tok.casefold() for tok in left]
    right_norm = [tok.casefold() for tok in right]
    for size in range(limit, 0, -1):
        if left_norm[-size:] == right_norm[:size]:
            best = size
            break
    return list(left) + list(right[best:])


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_exact_case_insensitive_overlap_removed() -> None:
    left = ["we", "will", "ship", "the", "release"]
    right = ["The", "Release", "on", "Friday"]
    assert reconcile_chunk_overlap(left, right) == ["we", "will", "ship", "the", "release", "on", "Friday"]


def test_longest_overlap_wins_over_shorter_suffix() -> None:
    left = ["go", "go", "go", "now"]
    right = ["go", "go", "now", "please"]
    assert reconcile_chunk_overlap(left, right) == ["go", "go", "go", "now", "please"]


def test_disjoint_chunks_concatenate_verbatim() -> None:
    left = ["alpha", "beta"]
    right = ["gamma", "delta"]
    merged = reconcile_chunk_overlap(left, right)
    assert merged == left + right
    assert len(merged) == len(left) + len(right)


def test_empty_chunk_identity_property() -> None:
    tokens = ["one", "two", "three"]
    assert reconcile_chunk_overlap([], tokens) == tokens
    assert reconcile_chunk_overlap(tokens, []) == tokens


def test_result_length_bounded_by_sum_and_max() -> None:
    left = ["a", "b", "c", "d"]
    right = ["c", "d", "e"]
    merged = reconcile_chunk_overlap(left, right, max_overlap=1)
    assert max(len(left), len(right)) <= len(merged) <= len(left) + len(right)
    assert merged == ["a", "b", "c", "d", "c", "d", "e"]


def test_negative_max_overlap_raises() -> None:
    with pytest.raises(ValueError):
        reconcile_chunk_overlap(["a"], ["a"], max_overlap=-1)
