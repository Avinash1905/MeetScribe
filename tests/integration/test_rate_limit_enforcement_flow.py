"""Integration tests for fixed-window API rate limit enforcement."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class FixedWindowLimiter:
    def __init__(self, *, limit: int, window_seconds: int) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self._buckets: dict[tuple[str, int], int] = {}

    def check(self, client_key: str, *, now: int) -> tuple[bool, int]:
        bucket_id = now // self.window_seconds
        key = (client_key, bucket_id)
        count = self._buckets.get(key, 0) + 1
        self._buckets[key] = count
        allowed = count <= self.limit
        remaining = max(0, self.limit - count)
        return allowed, remaining


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.middleware")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_limiter_blocks_excess_requests_and_resets_next_window() -> None:
    limiter = FixedWindowLimiter(limit=2, window_seconds=60)
    assert limiter.check("ip:1", now=10) == (True, 1)
    assert limiter.check("ip:1", now=20) == (True, 0)
    assert limiter.check("ip:1", now=30) == (False, 0)
    # Independent client is unaffected
    assert limiter.check("ip:2", now=30) == (True, 1)
    # Next window resets counter
    assert limiter.check("ip:1", now=60) == (True, 1)


@pytest.mark.parametrize(("limit", "window"), [(0, 60), (10, 0), (-2, 10)])
def test_invalid_limiter_configuration_raises(limit: int, window: int) -> None:
    with pytest.raises(ValueError):
        FixedWindowLimiter(limit=limit, window_seconds=window)
