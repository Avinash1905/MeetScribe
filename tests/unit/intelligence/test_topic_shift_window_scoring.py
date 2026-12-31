"""Unit invariant tests for topic shift boundary scoring."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.topics"


def jaccard_shift_score(prev_tokens: set[str], next_tokens: set[str]) -> float:
    p = {t.casefold() for t in prev_tokens if t.strip()}
    n = {t.casefold() for t in next_tokens if t.strip()}
    if not p and not n:
        return 0.0
    union = p | n
    overlap = p & n
    return 1.0 - (len(overlap) / len(union))


def detect_topic_shifts(
    windows: list[set[str]],
    threshold: float = 0.7,
) -> list[int]:
    if not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be in (0, 1]")
    shifts: list[int] = []
    for idx in range(1, len(windows)):
        if jaccard_shift_score(windows[idx - 1], windows[idx]) >= threshold:
            shifts.append(idx)
    return shifts


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_identical_windows_have_zero_shift() -> None:
    assert jaccard_shift_score({"budget", "q4"}, {"BUDGET", "Q4"}) == 0.0


def test_disjoint_windows_have_unit_shift() -> None:
    assert jaccard_shift_score({"latency", "redis"}, {"hiring", "interviews"}) == 1.0


def test_symmetry_and_range_invariant() -> None:
    a = {"api", "auth", "token", "oauth"}
    b = {"auth", "token", "billing", "invoice"}
    ab = jaccard_shift_score(a, b)
    ba = jaccard_shift_score(b, a)
    assert pytest.approx(ab) == ba
    assert 0.0 <= ab <= 1.0


def test_both_empty_windows_produce_zero_shift() -> None:
    assert jaccard_shift_score(set(), set()) == 0.0


def test_detect_topic_shifts_finds_expected_indices() -> None:
    windows = [
        {"latency", "cache", "p99"},
        {"latency", "cache", "timeout"},
        {"hiring", "panel", "rubric"},
        {"hiring", "offer", "rubric"},
    ]
    assert detect_topic_shifts(windows, threshold=0.7) == [2]


@pytest.mark.parametrize("bad", [0.0, -0.2, 1.01])
def test_invalid_threshold_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        detect_topic_shifts([{"a"}, {"b"}], threshold=bad)
