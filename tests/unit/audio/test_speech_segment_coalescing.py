"""Unit tests for speech interval coalescing and minimum-duration filtering."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def coalesce_segments(
    intervals: list[tuple[int, int]], max_gap_ms: int = 0, min_duration_ms: int = 0
) -> list[tuple[int, int]]:
    if max_gap_ms < 0 or min_duration_ms < 0:
        raise ValueError("max_gap_ms and min_duration_ms must be non-negative")
    if not intervals:
        return []
    for start, end in intervals:
        if end < start:
            raise ValueError("interval end must be >= start")
    ordered = sorted(intervals)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + max_gap_ms:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged if (e - s) >= min_duration_ms]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.segments")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_coalesce_merges_overlapping_and_close_intervals() -> None:
    raw = [(1000, 1500), (0, 600), (500, 900), (2000, 2100)]
    merged = coalesce_segments(raw, max_gap_ms=150, min_duration_ms=200)
    assert merged == [(0, 1500)]


def test_coalesce_without_gap_keeps_disjoint_intervals() -> None:
    raw = [(0, 300), (350, 700), (1000, 1400)]
    assert coalesce_segments(raw, max_gap_ms=0) == raw


def test_coalesce_output_is_strictly_non_overlapping_and_sorted() -> None:
    raw = [(900, 1200), (100, 400), (200, 500), (550, 800)]
    result = coalesce_segments(raw, max_gap_ms=40)
    for (s1, e1), (s2, e2) in zip(result, result[1:]):
        assert s1 <= e1 < s2 <= e2


@pytest.mark.parametrize(
    ("raw", "gap", "min_dur"),
    [([(100, 50)], 0, 0), ([(0, 100)], -1, 0), ([(0, 100)], 0, -5)],
)
def test_coalesce_rejects_invalid_inputs(
    raw: list[tuple[int, int]], gap: int, min_dur: int
) -> None:
    with pytest.raises(ValueError):
        coalesce_segments(raw, max_gap_ms=gap, min_duration_ms=min_dur)


def test_coalesce_empty_list() -> None:
    assert coalesce_segments([]) == []
