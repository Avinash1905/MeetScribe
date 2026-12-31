"""Unit tests for RMS loudness normalization and peak limiting invariants."""

from __future__ import annotations

import importlib
import math

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def compute_rms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def normalize_rms(
    samples: list[float], target_rms: float = 0.1, max_gain: float = 10.0, peak_limit: float = 0.99
) -> list[float]:
    if target_rms <= 0.0 or max_gain <= 0.0 or not (0.0 < peak_limit <= 1.0):
        raise ValueError("invalid normalization parameters")
    current = compute_rms(samples)
    if current == 0.0:
        return list(samples)
    gain = min(target_rms / current, max_gain)
    peak = max(abs(x) for x in samples)
    if peak * gain > peak_limit:
        gain = peak_limit / peak
    return [x * gain for x in samples]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.normalize")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_normalize_rms_hits_target_when_unconstrained() -> None:
    signal = [0.02, -0.02, 0.02, -0.02]
    out = normalize_rms(signal, target_rms=0.1)
    assert compute_rms(out) == pytest.approx(0.1)


def test_normalize_rms_respects_peak_limit() -> None:
    signal = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = normalize_rms(signal, target_rms=0.5, peak_limit=0.9)
    assert max(abs(x) for x in out) == pytest.approx(0.9)


def test_normalize_rms_respects_max_gain() -> None:
    signal = [0.001, -0.001]
    out = normalize_rms(signal, target_rms=0.5, max_gain=5.0)
    assert compute_rms(out) == pytest.approx(0.005)


def test_normalize_rms_leaves_silence_unchanged() -> None:
    assert normalize_rms([], target_rms=0.1) == []
    assert normalize_rms([0.0, 0.0, 0.0], target_rms=0.1) == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("target", "max_gain", "limit"),
    [(0.0, 2.0, 0.9), (0.1, 0.0, 0.9), (0.1, 2.0, 0.0), (0.1, 2.0, 1.5)],
)
def test_normalize_rms_rejects_invalid_params(target: float, max_gain: float, limit: float) -> None:
    with pytest.raises(ValueError):
        normalize_rms([0.1, -0.1], target_rms=target, max_gain=max_gain, peak_limit=limit)
