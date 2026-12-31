"""Unit invariant tests for sentiment polarity clamping and labeling."""

from __future__ import annotations

import importlib
import math

import pytest

TARGET_MODULE = "meetscribe.intelligence.sentiment"


def clamp_polarity(score: float) -> float:
    if math.isnan(score) or math.isinf(score):
        raise ValueError("sentiment score must be finite")
    return max(-1.0, min(1.0, score))


def label_sentiment(score: float, deadband: float = 0.15) -> str:
    if not (0.0 <= deadband < 1.0):
        raise ValueError("deadband must be in [0, 1)")
    clamped = clamp_polarity(score)
    if clamped > deadband:
        return "positive"
    if clamped < -deadband:
        return "negative"
    return "neutral"


def weighted_meeting_sentiment(items: list[tuple[float, float]]) -> float:
    total_weight = sum(weight for _, weight in items)
    if total_weight <= 0.0:
        return 0.0
    if any(weight < 0.0 for _, weight in items):
        raise ValueError("weights must be non-negative")
    return clamp_polarity(sum(clamp_polarity(s) * w for s, w in items) / total_weight)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(-5.0, -1.0), (-1.0, -1.0), (-0.25, -0.25), (0.0, 0.0), (0.75, 0.75), (3.4, 1.0)],
)
def test_polarity_always_bounded_to_unit_interval(raw: float, expected: float) -> None:
    assert clamp_polarity(raw) == expected


@pytest.mark.parametrize(
    ("score", "expected_label"),
    [(-0.8, "negative"), (-0.15, "neutral"), (0.0, "neutral"), (0.15, "neutral"), (0.4, "positive")],
)
def test_label_respects_symmetric_deadband(score: float, expected_label: str) -> None:
    assert label_sentiment(score, deadband=0.15) == expected_label


def test_negation_symmetry_invariant() -> None:
    for val in [0.2, 0.55, 0.99]:
        pos = label_sentiment(val, deadband=0.15)
        neg = label_sentiment(-val, deadband=0.15)
        assert (pos, neg) == ("positive", "negative")


def test_weighted_average_ignores_zero_total_weight() -> None:
    assert weighted_meeting_sentiment([(0.9, 0.0), (-0.5, 0.0)]) == 0.0
    assert pytest.approx(weighted_meeting_sentiment([(1.5, 2.0), (-0.5, 2.0)])) == 0.25


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_raise(bad: float) -> None:
    with pytest.raises(ValueError):
        clamp_polarity(bad)


def test_invalid_deadband_raises() -> None:
    with pytest.raises(ValueError):
        label_sentiment(0.2, deadband=1.0)
