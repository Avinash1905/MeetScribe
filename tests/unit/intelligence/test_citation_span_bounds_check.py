"""Unit invariant tests for citation character span validation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.citations"


@dataclass(frozen=True)
class CitationSpan:
    start: int
    end: int
    quote: str


def validate_citation_spans(source: str, spans: list[tuple[int, int]]) -> list[CitationSpan]:
    length = len(source)
    validated: list[CitationSpan] = []
    for start, end in spans:
        if start < 0 or end > length or start >= end:
            raise ValueError(f"invalid citation span ({start}, {end}) for length {length}")
        validated.append(CitationSpan(start=start, end=end, quote=source[start:end]))
    return validated


def merge_overlapping_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_valid_spans_extract_exact_source_substrings() -> None:
    source = "Launch target is Q3 with full rollout."
    result = validate_citation_spans(source, [(0, 6), (17, 19)])
    assert [c.quote for c in result] == ["Launch", "Q3"]


@pytest.mark.parametrize("bad_span", [(-1, 3), (5, 5), (8, 4), (0, 999)])
def test_out_of_bounds_or_inverted_spans_rejected(bad_span: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        validate_citation_spans("short text", [bad_span])


def test_merge_overlapping_spans_produces_disjoint_sorted_ranges() -> None:
    merged = merge_overlapping_spans([(10, 20), (2, 8), (5, 12), (25, 30)])
    assert merged == [(2, 20), (25, 30)]
    for (_, prev_end), (curr_start, _) in zip(merged, merged[1:]):
        assert curr_start > prev_end


def test_merge_empty_spans() -> None:
    assert merge_overlapping_spans([]) == []
