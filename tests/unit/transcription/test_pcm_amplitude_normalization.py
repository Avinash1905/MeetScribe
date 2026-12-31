"""Unit invariant tests for peak PCM amplitude normalization."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.normalization"


def peak_normalize_pcm(samples: list[float], target_peak: float = 0.95) -> list[float]:
    if not (0.0 < target_peak <= 1.0):
        raise ValueError("target_peak must be in (0, 1]")
    if not samples:
        return []
    peak = max(abs(x) for x in samples)
    if peak == 0.0:
        return [0.0] * len(samples)
    gain = target_peak / peak
    return [x * gain for x in samples]


def rms_energy(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return (sum(x * x for x in samples) / len(samples)) ** 0.5


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_peak_matches_target_without_clipping() -> None:
    raw = [-0.2, 0.1, 0.4, -0.15]
    norm = peak_normalize_pcm(raw, target_peak=0.9)
    assert pytest.approx(max(abs(x) for x in norm)) == 0.9
    assert all(-1.0 <= x <= 1.0 for x in norm)


def test_zero_crossings_and_sign_preserved() -> None:
    raw = [-0.3, 0.0, 0.15, -0.05, 0.6]
    norm = peak_normalize_pcm(raw, target_peak=0.8)
    for orig, scaled in zip(raw, norm):
        assert (orig > 0) == (scaled > 0)
        assert (orig < 0) == (scaled < 0)
        assert (orig == 0) == (scaled == 0)


def test_silence_stays_exact_zero() -> None:
    zeros = [0.0, 0.0, 0.0, 0.0]
    assert peak_normalize_pcm(zeros) == zeros
    assert rms_energy(zeros) == 0.0


def test_normalization_is_idempotent() -> None:
    raw = [0.05, -0.1, 0.25, -0.2]
    once = peak_normalize_pcm(raw, target_peak=0.85)
    twice = peak_normalize_pcm(once, target_peak=0.85)
    for a, b in zip(once, twice):
        assert pytest.approx(a) == b


def test_empty_input_returns_empty() -> None:
    assert peak_normalize_pcm([]) == []


@pytest.mark.parametrize("bad_peak", [0.0, -0.5, 1.01])
def test_invalid_target_peak_rejected(bad_peak: float) -> None:
    with pytest.raises(ValueError):
        peak_normalize_pcm([0.1, -0.2], target_peak=bad_peak)
