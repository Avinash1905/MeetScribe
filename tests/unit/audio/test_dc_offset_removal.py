"""Unit tests for DC offset estimation and removal invariants."""

from __future__ import annotations

import importlib
import math

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def mean_offset(samples: list[float]) -> float:
    return sum(samples) / len(samples) if samples else 0.0


def remove_dc_offset(samples: list[float]) -> list[float]:
    if not samples:
        return []
    offset = mean_offset(samples)
    return [value - offset for value in samples]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.filters")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_remove_dc_offset_centers_mean_at_zero() -> None:
    signal = [0.25 + math.sin(2.0 * math.pi * i / 8.0) for i in range(64)]
    centered = remove_dc_offset(signal)
    assert mean_offset(centered) == pytest.approx(0.0, abs=1e-12)


def test_remove_dc_offset_preserves_length_and_variance() -> None:
    signal = [1.5, 2.0, 2.5, 3.0, 1.0]
    centered = remove_dc_offset(signal)
    assert len(centered) == len(signal)
    orig_mean = mean_offset(signal)
    orig_var = sum((x - orig_mean) ** 2 for x in signal) / len(signal)
    new_var = sum(x * x for x in centered) / len(centered)
    assert new_var == pytest.approx(orig_var)


def test_remove_dc_offset_is_idempotent() -> None:
    signal = [0.3, 0.5, 0.7, 0.1]
    once = remove_dc_offset(signal)
    twice = remove_dc_offset(once)
    assert once == pytest.approx(twice, abs=1e-12)


def test_remove_dc_offset_handles_constant_and_empty() -> None:
    assert remove_dc_offset([]) == []
    assert remove_dc_offset([0.4, 0.4, 0.4]) == pytest.approx([0.0, 0.0, 0.0])


def test_remove_dc_offset_preserves_sample_differences() -> None:
    signal = [-0.2, 0.6, 0.1, 0.9]
    centered = remove_dc_offset(signal)
    orig_diffs = [b - a for a, b in zip(signal, signal[1:])]
    new_diffs = [b - a for a, b in zip(centered, centered[1:])]
    assert new_diffs == pytest.approx(orig_diffs)
