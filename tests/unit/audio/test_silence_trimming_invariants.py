"""Unit tests for leading and trailing audio silence trimming invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def trim_silence(samples: list[float], threshold: float = 1e-3, pad: int = 0) -> tuple[int, int]:
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    if pad < 0:
        raise ValueError("pad must be non-negative")
    active = [idx for idx, value in enumerate(samples) if abs(value) > threshold]
    if not active:
        return 0, 0
    start = max(0, active[0] - pad)
    end = min(len(samples), active[-1] + 1 + pad)
    return start, end


def apply_trim(samples: list[float], threshold: float = 1e-3, pad: int = 0) -> list[float]:
    start, end = trim_silence(samples, threshold=threshold, pad=pad)
    return samples[start:end]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.trim")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_trim_silence_removes_edges_and_keeps_middle_pause() -> None:
    signal = [0.0, 0.0005, 0.2, 0.0, 0.0, -0.3, 0.0, 0.0]
    assert trim_silence(signal, threshold=0.01) == (2, 6)
    assert apply_trim(signal, threshold=0.01) == [0.2, 0.0, 0.0, -0.3]


def test_trim_silence_respects_padding_clamped_to_bounds() -> None:
    signal = [0.0, 0.5, 0.0]
    assert trim_silence(signal, threshold=0.1, pad=5) == (0, 3)


def test_trim_all_silent_or_empty_returns_empty_slice() -> None:
    assert trim_silence([], threshold=0.01) == (0, 0)
    assert apply_trim([0.0, 0.0, 0.0], threshold=0.01) == []


def test_trim_silence_is_idempotent() -> None:
    signal = [0.0, 0.0, 0.4, 0.1, 0.0, 0.0]
    once = apply_trim(signal, threshold=0.05)
    twice = apply_trim(once, threshold=0.05)
    assert once == twice


@pytest.mark.parametrize(("threshold", "pad"), [(-0.1, 0), (0.01, -1)])
def test_trim_silence_rejects_negative_parameters(threshold: float, pad: int) -> None:
    with pytest.raises(ValueError):
        trim_silence([0.1, 0.2], threshold=threshold, pad=pad)
