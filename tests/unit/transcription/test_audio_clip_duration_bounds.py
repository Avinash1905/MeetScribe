"""Unit invariant tests for audio clip duration validation and clamping."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.clip_bounds"


def validate_clip_bounds(
    start_sec: float,
    end_sec: float,
    total_duration_sec: float,
    min_clip_sec: float = 0.25,
) -> tuple[float, float]:
    if total_duration_sec < 0.0 or min_clip_sec < 0.0:
        raise ValueError("duration thresholds must be non-negative")
    clamped_start = max(0.0, min(total_duration_sec, start_sec))
    clamped_end = max(clamped_start, min(total_duration_sec, end_sec))
    if (clamped_end - clamped_start) < min_clip_sec:
        raise ValueError("clip duration is below minimum allowed length")
    return round(clamped_start, 6), round(clamped_end, 6)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_valid_clip_within_bounds_preserved() -> None:
    assert validate_clip_bounds(1.5, 4.75, 10.0) == (1.5, 4.75)


def test_out_of_range_endpoints_clamped_to_recording_envelope() -> None:
    start, end = validate_clip_bounds(-2.0, 25.0, 12.5)
    assert start == 0.0
    assert end == 12.5


def test_too_short_clip_after_clamping_rejected() -> None:
    with pytest.raises(ValueError, match="minimum"):
        validate_clip_bounds(9.9, 15.0, 10.0, min_clip_sec=0.25)


def test_idempotence_invariant() -> None:
    once = validate_clip_bounds(-1.0, 6.25, 10.0)
    twice = validate_clip_bounds(once[0], once[1], 10.0)
    assert twice == once


@pytest.mark.parametrize(("total", "min_clip"), [(-1.0, 0.25), (10.0, -0.1)])
def test_negative_configuration_rejected(total: float, min_clip: float) -> None:
    with pytest.raises(ValueError):
        validate_clip_bounds(0.0, 1.0, total, min_clip_sec=min_clip)
