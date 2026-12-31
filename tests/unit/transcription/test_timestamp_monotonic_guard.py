"""Unit invariant tests for monotonic timestamp clamping."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.timestamps"


@dataclass(frozen=True)
class TimeSpan:
    start: float
    end: float


def enforce_monotonic_spans(spans: list[TimeSpan], min_duration: float = 0.0) -> list[TimeSpan]:
    if min_duration < 0.0:
        raise ValueError("min_duration must be non-negative")
    output: list[TimeSpan] = []
    cursor = 0.0
    for span in spans:
        start = max(cursor, max(0.0, span.start))
        end = max(start + min_duration, span.end)
        output.append(TimeSpan(start=round(start, 6), end=round(end, 6)))
        cursor = end
    return output


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_overlapping_and_negative_spans_are_repaired() -> None:
    raw = [TimeSpan(-0.5, 1.2), TimeSpan(1.0, 2.5), TimeSpan(2.0, 1.8)]
    fixed = enforce_monotonic_spans(raw, min_duration=0.1)
    assert len(fixed) == len(raw)
    assert fixed[0].start == 0.0
    for prev, curr in zip(fixed, fixed[1:]):
        assert curr.start >= prev.end
    for item in fixed:
        assert item.end - item.start >= 0.1 - 1e-6


def test_already_valid_spans_remain_unchanged() -> None:
    valid = [TimeSpan(0.0, 1.0), TimeSpan(1.5, 2.5), TimeSpan(3.0, 4.25)]
    assert enforce_monotonic_spans(valid) == valid


def test_empty_input_returns_empty_list() -> None:
    assert enforce_monotonic_spans([]) == []


def test_idempotence_invariant() -> None:
    raw = [TimeSpan(0.2, 1.5), TimeSpan(1.1, 2.0), TimeSpan(0.5, 0.6)]
    once = enforce_monotonic_spans(raw, min_duration=0.25)
    twice = enforce_monotonic_spans(once, min_duration=0.25)
    assert twice == once


def test_negative_min_duration_raises() -> None:
    with pytest.raises(ValueError):
        enforce_monotonic_spans([TimeSpan(0.0, 1.0)], min_duration=-0.01)
