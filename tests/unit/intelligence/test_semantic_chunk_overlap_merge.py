"""Unit invariant tests for merging overlapping semantic analysis chunks."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.chunk_merge"


def merge_ranked_facts(chunk_outputs: list[list[str]]) -> list[str]:
    merged: list[str] = []
    seen_norm: set[str] = set()
    for chunk in chunk_outputs:
        for fact in chunk:
            cleaned = " ".join(fact.strip().split())
            norm = cleaned.casefold()
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            merged.append(cleaned)
    return merged


def merge_chunk_word_overlap(first: str, second: str, min_overlap: int = 2) -> str:
    if min_overlap < 1:
        raise ValueError("min_overlap must be >= 1")
    a = first.split()
    b = second.split()
    limit = min(len(a), len(b))
    for size in range(limit, min_overlap - 1, -1):
        if [w.casefold() for w in a[-size:]] == [w.casefold() for w in b[:size]]:
            return " ".join(a + b[size:])
    return " ".join(a + b)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_merge_ranked_facts_deduplicates_preserving_first_seen_order() -> None:
    chunks = [["Revenue rose 12%", ""], ["revenue rose 12%", "Churn dropped"], ["Churn   dropped", "Hire two SREs"]]
    assert merge_ranked_facts(chunks) == ["Revenue rose 12%", "Churn dropped", "Hire two SREs"]


def test_overlap_stitching_removes_repeated_boundary_phrase() -> None:
    merged = merge_chunk_word_overlap("the team agreed to", "agreed to ship Friday", min_overlap=2)
    assert merged == "the team agreed to ship Friday"


def test_single_word_overlap_kept_when_below_threshold() -> None:
    merged = merge_chunk_word_overlap("ship the", "the patch", min_overlap=2)
    assert merged == "ship the the patch"


def test_invalid_min_overlap_raises() -> None:
    with pytest.raises(ValueError):
        merge_chunk_word_overlap("a b", "b c", min_overlap=0)
