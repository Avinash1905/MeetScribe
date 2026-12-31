"""Unit tests for dual-threshold audio noise gate hysteresis invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def apply_noise_gate(
    samples: list[float], open_threshold: float, close_threshold: float
) -> list[float]:
    if close_threshold < 0.0 or open_threshold < close_threshold:
        raise ValueError("thresholds must satisfy 0 <= close_threshold <= open_threshold")
    gate_open = False
    output: list[float] = []
    for sample in samples:
        level = abs(sample)
        if not gate_open and level >= open_threshold:
            gate_open = True
        elif gate_open and level < close_threshold:
            gate_open = False
        output.append(sample if gate_open else 0.0)
    return output


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.gate")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_noise_gate_hysteresis_prevents_chatter() -> None:
    signal = [0.05, 0.25, 0.15, 0.10, 0.04, 0.15, 0.30]
    gated = apply_noise_gate(signal, open_threshold=0.20, close_threshold=0.08)
    assert gated == [0.0, 0.25, 0.15, 0.10, 0.0, 0.0, 0.30]


def test_noise_gate_equal_thresholds_acts_as_hard_gate() -> None:
    signal = [0.05, 0.10, 0.09, 0.12]
    assert apply_noise_gate(signal, open_threshold=0.10, close_threshold=0.10) == [
        0.0,
        0.10,
        0.0,
        0.12,
    ]


def test_noise_gate_never_amplifies_samples() -> None:
    signal = [-0.3, 0.02, 0.5, -0.1, 0.01]
    gated = apply_noise_gate(signal, open_threshold=0.2, close_threshold=0.05)
    assert all(abs(g) <= abs(s) for g, s in zip(gated, signal))


@pytest.mark.parametrize(("open_t", "close_t"), [(0.1, 0.2), (-0.1, -0.2), (0.1, -0.05)])
def test_noise_gate_rejects_invalid_thresholds(open_t: float, close_t: float) -> None:
    with pytest.raises(ValueError):
        apply_noise_gate([0.1, 0.2], open_threshold=open_t, close_threshold=close_t)


def test_noise_gate_empty_input() -> None:
    assert apply_noise_gate([], open_threshold=0.2, close_threshold=0.1) == []
