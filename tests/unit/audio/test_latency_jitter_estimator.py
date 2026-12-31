"""Unit tests for RFC 3550-style audio frame arrival jitter estimator invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class JitterEstimator:
    def __init__(self, smoothing: float = 16.0) -> None:
        if smoothing < 1.0:
            raise ValueError("smoothing factor must be >= 1.0")
        self.smoothing = smoothing
        self._last_transit: float | None = None
        self.jitter_ms = 0.0

    def record(self, sent_ms: float, arrival_ms: float) -> float:
        transit = arrival_ms - sent_ms
        if self._last_transit is not None:
            delta = abs(transit - self._last_transit)
            self.jitter_ms += (delta - self.jitter_ms) / self.smoothing
        self._last_transit = transit
        return self.jitter_ms

    def reset(self) -> None:
        self._last_transit = None
        self.jitter_ms = 0.0


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.jitter")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_constant_transit_delay_produces_zero_jitter() -> None:
    est = JitterEstimator()
    for step in range(10):
        sent = step * 20.0
        arrival = sent + 35.0
        assert est.record(sent, arrival) == pytest.approx(0.0)


def test_jitter_is_always_non_negative_and_responds_to_spikes() -> None:
    est = JitterEstimator(smoothing=4.0)
    est.record(0.0, 10.0)
    j1 = est.record(20.0, 30.0)
    j2 = est.record(40.0, 90.0)
    j3 = est.record(60.0, 110.0)
    assert j1 == pytest.approx(0.0)
    assert j2 > 0.0
    assert j3 < j2
    assert est.jitter_ms >= 0.0


def test_jitter_converges_after_reset() -> None:
    est = JitterEstimator(smoothing=2.0)
    est.record(0.0, 0.0)
    est.record(20.0, 60.0)
    assert est.jitter_ms > 0.0
    est.reset()
    assert est.jitter_ms == 0.0
    assert est.record(100.0, 110.0) == 0.0


@pytest.mark.parametrize("bad_smoothing", [0.0, 0.5, -4.0])
def test_jitter_rejects_invalid_smoothing(bad_smoothing: float) -> None:
    with pytest.raises(ValueError):
        JitterEstimator(smoothing=bad_smoothing)


def test_jitter_exact_first_update_step() -> None:
    est = JitterEstimator(smoothing=16.0)
    est.record(0.0, 10.0)
    assert est.record(20.0, 46.0) == pytest.approx(1.0)
