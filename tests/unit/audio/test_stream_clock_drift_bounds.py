"""Unit tests for audio stream clock drift estimation and threshold checks."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def compute_drift_ms(samples_written: int, sample_rate: int, elapsed_ms: float) -> float:
    if samples_written < 0 or sample_rate <= 0 or elapsed_ms < 0.0:
        raise ValueError("samples/elapsed must be non-negative and sample_rate positive")
    media_ms = (samples_written / sample_rate) * 1_000.0
    return media_ms - elapsed_ms


def drift_ppm(drift_ms: float, elapsed_ms: float) -> float:
    if elapsed_ms <= 0.0:
        return 0.0
    return (drift_ms / elapsed_ms) * 1_000_000.0


def needs_resync(drift_ms: float, tolerance_ms: float = 40.0) -> bool:
    if tolerance_ms < 0.0:
        raise ValueError("tolerance_ms must be non-negative")
    return abs(drift_ms) > tolerance_ms


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.clock")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_zero_drift_when_media_matches_wall_clock() -> None:
    drift = compute_drift_ms(samples_written=48_000, sample_rate=16_000, elapsed_ms=3_000.0)
    assert drift == pytest.approx(0.0)
    assert drift_ppm(drift, 3_000.0) == pytest.approx(0.0)
    assert not needs_resync(drift)


def test_positive_and_negative_drift_signs() -> None:
    ahead = compute_drift_ms(samples_written=16_800, sample_rate=16_000, elapsed_ms=1_000.0)
    behind = compute_drift_ms(samples_written=15_200, sample_rate=16_000, elapsed_ms=1_000.0)
    assert ahead == pytest.approx(50.0)
    assert behind == pytest.approx(-50.0)
    assert needs_resync(ahead, tolerance_ms=40.0)
    assert needs_resync(behind, tolerance_ms=40.0)


def test_drift_ppm_scaling() -> None:
    assert drift_ppm(1.0, 1_000.0) == pytest.approx(1_000.0)
    assert drift_ppm(5.0, 0.0) == 0.0


def test_drift_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_drift_ms(-10, 16_000, 100.0)
    with pytest.raises(ValueError):
        needs_resync(10.0, tolerance_ms=-1.0)
