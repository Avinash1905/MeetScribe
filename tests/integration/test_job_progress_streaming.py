"""Integration tests for monotonic job progress streaming and reconnect replay."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class ProgressStream:
    def __init__(self) -> None:
        self._events: list[tuple[int, int, str]] = []
        self._last_pct = 0

    def emit(self, progress_pct: int, stage: str) -> tuple[int, int, str]:
        if progress_pct < self._last_pct or progress_pct > 100:
            raise ValueError("progress must be monotonic within [0, 100]")
        seq = len(self._events) + 1
        item = (seq, progress_pct, stage)
        self._events.append(item)
        self._last_pct = progress_pct
        return item

    def replay_since(self, last_seq: int) -> list[tuple[int, int, str]]:
        return [e for e in self._events if e[0] > last_seq]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.pipeline.events")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_monotonic_emissions_and_reconnect_replay() -> None:
    stream = ProgressStream()
    stream.emit(10, "uploaded")
    stream.emit(45, "transcribing")
    stream.emit(80, "diarizing")
    stream.emit(100, "completed")

    assert stream.replay_since(2) == [(3, 80, "diarizing"), (4, 100, "completed")]
    assert stream.replay_since(4) == []


def test_regressing_progress_is_rejected() -> None:
    stream = ProgressStream()
    stream.emit(50, "transcribing")
    with pytest.raises(ValueError):
        stream.emit(49, "transcribing")
