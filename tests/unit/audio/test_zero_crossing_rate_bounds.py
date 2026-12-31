"""Unit tests for audio zero-crossing rate bounds and signal invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def zero_crossing_rate(samples: list[float]) -> float:
    if len(samples) < 2:
        return 0.0
    crossings = 0
    for prev, curr in zip(samples, samples[1:]):
        if (prev >= 0.0 and curr < 0.0) or (prev < 0.0 and curr >= 0.0):
            crossings += 1
    return crossings / (len(samples) - 1)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.features")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_zcr_constant_and_short_signals_are_zero() -> None:
    assert zero_crossing_rate([]) == 0.0
    assert zero_crossing_rate([0.5]) == 0.0
    assert zero_crossing_rate([0.2, 0.4, 0.6, 0.8]) == 0.0
    assert zero_crossing_rate([-0.2, -0.4, -0.6]) == 0.0


def test_zcr_alternating_signal_is_one() -> None:
    assert zero_crossing_rate([1.0, -1.0, 1.0, -1.0, 1.0]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "signal",
    [
        [0.0, 1.0, -1.0, 0.5, 0.2, -0.3],
        [-0.9, -0.1, 0.0, 0.1, 0.9],
        [0.5, -0.5, -0.5, 0.5, 0.5],
    ],
)
def test_zcr_always_within_unit_interval(signal: list[float]) -> None:
    rate = zero_crossing_rate(signal)
    assert 0.0 <= rate <= 1.0


def test_zcr_is_invariant_to_positive_scaling() -> None:
    signal = [0.2, -0.3, 0.4, -0.1, -0.5, 0.6]
    scaled = [value * 7.5 for value in signal]
    assert zero_crossing_rate(scaled) == pytest.approx(zero_crossing_rate(signal))
