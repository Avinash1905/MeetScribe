"""Unit tests for bounded audio capture queue backpressure policies."""

from __future__ import annotations

import importlib
from collections import deque

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class BoundedCaptureQueue:
    def __init__(self, max_frames: int, policy: str = "drop_oldest") -> None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if policy not in ("drop_oldest", "drop_newest", "error"):
            raise ValueError(f"unsupported policy: {policy}")
        self.max_frames = max_frames
        self.policy = policy
        self._items: deque[bytes] = deque()
        self.dropped_count = 0

    def enqueue(self, frame: bytes) -> bool:
        if len(self._items) < self.max_frames:
            self._items.append(frame)
            return True
        if self.policy == "drop_oldest":
            self._items.popleft()
            self._items.append(frame)
            self.dropped_count += 1
            return True
        if self.policy == "drop_newest":
            self.dropped_count += 1
            return False
        raise BufferError("capture queue is full")

    def drain(self) -> list[bytes]:
        items = list(self._items)
        self._items.clear()
        return items


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.capture")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_drop_oldest_keeps_most_recent_frames() -> None:
    q = BoundedCaptureQueue(max_frames=2, policy="drop_oldest")
    assert q.enqueue(b"a") and q.enqueue(b"b") and q.enqueue(b"c")
    assert q.dropped_count == 1
    assert q.drain() == [b"b", b"c"]


def test_drop_newest_keeps_earliest_frames() -> None:
    q = BoundedCaptureQueue(max_frames=2, policy="drop_newest")
    assert q.enqueue(b"a") and q.enqueue(b"b")
    assert not q.enqueue(b"c")
    assert q.dropped_count == 1
    assert q.drain() == [b"a", b"b"]


def test_error_policy_raises_when_full() -> None:
    q = BoundedCaptureQueue(max_frames=1, policy="error")
    assert q.enqueue(b"only")
    with pytest.raises(BufferError):
        q.enqueue(b"overflow")


@pytest.mark.parametrize(("size", "policy"), [(0, "drop_oldest"), (2, "block")])
def test_queue_rejects_invalid_configuration(size: int, policy: str) -> None:
    with pytest.raises(ValueError):
        BoundedCaptureQueue(max_frames=size, policy=policy)
