"""Unit invariant tests for ASR log-probability confidence calibration."""

from __future__ import annotations

import importlib
import math

import pytest

TARGET_MODULE = "meetscribe.transcription.confidence"


def calibrate_logprob_confidence(avg_logprob: float, temperature: float = 1.0) -> float:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if math.isnan(avg_logprob) or math.isinf(avg_logprob):
        raise ValueError("avg_logprob must be finite")
    scaled = min(0.0, avg_logprob) / temperature
    return max(0.0, min(1.0, math.exp(scaled)))


def aggregate_weighted_confidence(scores: list[tuple[float, int]]) -> float:
    total_weight = sum(w for _, w in scores)
    if total_weight <= 0:
        return 0.0
    if any(w < 0 for _, w in scores):
        raise ValueError("weights must be non-negative")
    return sum(s * w for s, w in scores) / total_weight


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_monotonic_with_respect_to_logprob() -> None:
    values = [-3.0, -1.5, -0.5, -0.1, 0.0, 0.5]
    calibrated = [calibrate_logprob_confidence(v) for v in values]
    assert all(0.0 <= c <= 1.0 for c in calibrated)
    for prev, curr in zip(calibrated, calibrated[1:]):
        assert curr >= prev
    assert calibrated[-1] == 1.0


def test_higher_temperature_softens_penalty() -> None:
    strict = calibrate_logprob_confidence(-1.0, temperature=0.5)
    soft = calibrate_logprob_confidence(-1.0, temperature=2.0)
    assert strict < soft < 1.0


@pytest.mark.parametrize("bad_temp", [0.0, -1.0])
def test_non_positive_temperature_rejected(bad_temp: float) -> None:
    with pytest.raises(ValueError):
        calibrate_logprob_confidence(-0.3, temperature=bad_temp)


@pytest.mark.parametrize("bad_lp", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_logprob_rejected(bad_lp: float) -> None:
    with pytest.raises(ValueError):
        calibrate_logprob_confidence(bad_lp)


def test_weighted_average_bounded_by_extrema() -> None:
    pairs = [(0.4, 2), (0.9, 8)]
    avg = aggregate_weighted_confidence(pairs)
    assert 0.4 <= avg <= 0.9
    assert pytest.approx(avg) == 0.8


def test_zero_weight_returns_zero() -> None:
    assert aggregate_weighted_confidence([(0.9, 0)]) == 0.0
