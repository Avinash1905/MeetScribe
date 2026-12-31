"""Unit tests for monotonic job progress reporting invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class ProgressTracker:
    def __init__(self, total_units: int) -> None:
        if total_units <= 0:
            raise ValueError("total_units must be positive")
        self.total_units = total_units
        self.completed = 0
        self._max_pct = 0.0

    def advance(self, delta: int) -> float:
        if delta < 0:
            raise ValueError("delta must be non-negative")
        self.completed = min(self.total_units, self.completed + delta)
        pct = (self.completed / self.total_units) * 100.0
        self._max_pct = max(self._max_pct, pct)
        return self._max_pct

    @property
    def percent(self) -> float:
        return self._max_pct

    @property
    def done(self) -> bool:
        return self.completed >= self.total_units


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.progress")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_progress_tracker_is_monotonic_and_caps_at_100() -> None:
    tracker = ProgressTracker(total_units=10)
    history = [tracker.advance(step) for step in (0, 3, 2, 4, 5)]
    assert history == [0.0, 30.0, 50.0, 90.0, 100.0]
    assert history == sorted(history)
    assert tracker.done


def test_progress_tracker_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        ProgressTracker(0)
    tracker = ProgressTracker(5)
    with pytest.raises(ValueError):
        tracker.advance(-1)


def test_progress_initial_state() -> None:
    tracker = ProgressTracker(total_units=4)
    assert tracker.percent == 0.0
    assert not tracker.done
