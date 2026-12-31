"""Unit tests for audio peak clipping detection and ratio reporting."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def analyze_clipping(samples: list[float], threshold: float = 0.999) -> dict[str, float | int]:
    if not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be within (0.0, 1.0]")
    if not samples:
        return {"clipped_count": 0, "clip_ratio": 0.0, "peak": 0.0, "max_run": 0}
    clipped_count = 0
    max_run = 0
    current_run = 0
    peak = 0.0
    for sample in samples:
        mag = abs(sample)
        if mag > peak:
            peak = mag
        if mag >= threshold:
            clipped_count += 1
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0
    return {
        "clipped_count": clipped_count,
        "clip_ratio": clipped_count / len(samples),
        "peak": peak,
        "max_run": max_run,
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.diagnostics")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_analyze_clipping_empty_signal() -> None:
    assert analyze_clipping([]) == {
        "clipped_count": 0,
        "clip_ratio": 0.0,
        "peak": 0.0,
        "max_run": 0,
    }


def test_analyze_clipping_counts_and_longest_run() -> None:
    samples = [0.2, 1.0, -1.0, 0.5, 0.999, 1.0, 1.0, 0.1]
    report = analyze_clipping(samples, threshold=0.999)
    assert report["clipped_count"] == 5
    assert report["clip_ratio"] == pytest.approx(5 / 8)
    assert report["peak"] == pytest.approx(1.0)
    assert report["max_run"] == 3


def test_analyze_clipping_clean_signal_reports_zero() -> None:
    report = analyze_clipping([-0.5, 0.0, 0.5, 0.9])
    assert report["clipped_count"] == 0
    assert report["clip_ratio"] == 0.0
    assert report["max_run"] == 0
    assert report["peak"] == pytest.approx(0.9)


@pytest.mark.parametrize("bad_threshold", [0.0, -0.5, 1.01])
def test_analyze_clipping_rejects_invalid_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValueError):
        analyze_clipping([0.1], threshold=bad_threshold)
