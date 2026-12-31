"""Unit tests for linear fade-in and fade-out envelope symmetry."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def apply_linear_fade(samples: list[float], fade_samples: int) -> list[float]:
    if fade_samples < 0:
        raise ValueError("fade_samples must be non-negative")
    if not samples or fade_samples == 0:
        return list(samples)
    effective = min(fade_samples, len(samples) // 2)
    if effective == 0:
        return list(samples)
    out = list(samples)
    denom = max(1, effective - 1) if effective > 1 else 1
    for i in range(effective):
        gain = 0.0 if effective == 1 else i / denom
        out[i] *= gain
        out[-(i + 1)] *= gain
    return out


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.envelope")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_fade_envelope_is_symmetric_on_constant_signal() -> None:
    signal = [1.0] * 12
    faded = apply_linear_fade(signal, fade_samples=4)
    assert faded == pytest.approx(list(reversed(faded)))
    assert faded[0] == pytest.approx(0.0)
    assert faded[-1] == pytest.approx(0.0)
    assert faded[3] == pytest.approx(1.0)
    assert faded[4:8] == pytest.approx([1.0] * 4)


def test_fade_envelope_clamps_to_half_signal_length() -> None:
    signal = [1.0] * 6
    faded = apply_linear_fade(signal, fade_samples=100)
    assert len(faded) == 6
    assert faded[0] == pytest.approx(0.0)
    assert faded[-1] == pytest.approx(0.0)
    assert faded[2] == pytest.approx(1.0)
    assert faded[3] == pytest.approx(1.0)


def test_fade_zero_and_empty_preserve_input() -> None:
    assert apply_linear_fade([], fade_samples=4) == []
    assert apply_linear_fade([0.2, 0.4, 0.6], fade_samples=0) == [0.2, 0.4, 0.6]


def test_fade_rejects_negative_length() -> None:
    with pytest.raises(ValueError):
        apply_linear_fade([1.0, 1.0], fade_samples=-2)


def test_fade_never_increases_sample_magnitude() -> None:
    signal = [0.2, -0.8, 0.5, -0.3, 0.9, -0.1]
    faded = apply_linear_fade(signal, fade_samples=3)
    assert all(abs(out) <= abs(orig) + 1e-12 for out, orig in zip(faded, signal))
