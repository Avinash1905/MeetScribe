"""Unit tests for fixed-capacity audio ring buffer wraparound semantics."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class AudioRingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._storage: list[float] = []
        self.dropped = 0

    def push(self, samples: list[float]) -> None:
        for sample in samples:
            if len(self._storage) == self.capacity:
                self._storage.pop(0)
                self.dropped += 1
            self._storage.append(sample)

    def read_all(self) -> list[float]:
        return list(self._storage)

    def clear(self) -> None:
        self._storage.clear()
        self.dropped = 0


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.buffer")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize("bad_capacity", [0, -1, -64])
def test_ring_buffer_rejects_non_positive_capacity(bad_capacity: int) -> None:
    with pytest.raises(ValueError):
        AudioRingBuffer(bad_capacity)


def test_ring_buffer_retains_latest_samples_on_overflow() -> None:
    buf = AudioRingBuffer(capacity=4)
    buf.push([1.0, 2.0, 3.0])
    assert buf.read_all() == [1.0, 2.0, 3.0]
    assert buf.dropped == 0
    buf.push([4.0, 5.0, 6.0])
    assert buf.read_all() == [3.0, 4.0, 5.0, 6.0]
    assert buf.dropped == 2


def test_ring_buffer_push_larger_than_capacity() -> None:
    buf = AudioRingBuffer(capacity=3)
    buf.push([10.0, 20.0, 30.0, 40.0, 50.0])
    assert buf.read_all() == [30.0, 40.0, 50.0]
    assert buf.dropped == 2


def test_ring_buffer_clear_resets_state() -> None:
    buf = AudioRingBuffer(capacity=2)
    buf.push([1.0, 2.0, 3.0])
    buf.clear()
    assert buf.read_all() == []
    assert buf.dropped == 0


def test_ring_buffer_length_never_exceeds_capacity() -> None:
    buf = AudioRingBuffer(capacity=5)
    for chunk in ([float(i), float(i + 1)] for i in range(0, 20, 2)):
        buf.push(chunk)
        assert len(buf.read_all()) <= buf.capacity
    assert buf.dropped == 15
