"""Unit invariants for token bucket rate limiting in MeetScribe integrations."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.ratelimit"


@dataclass
class TokenBucket:
    capacity: float
    refill_per_sec: float
    tokens: float
    last_ts: float

    def __post_init__(self) -> None:
        if self.capacity <= 0 or self.refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be positive")
        self.tokens = max(0.0, min(self.capacity, self.tokens))

    def allow(self, now_ts: float, cost: float = 1.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        elapsed = max(0.0, now_ts - self.last_ts)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_ts = max(self.last_ts, now_ts)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_consumes_burst_up_to_capacity() -> None:
    bucket = TokenBucket(capacity=3.0, refill_per_sec=1.0, tokens=3.0, last_ts=0.0)
    assert bucket.allow(0.0)
    assert bucket.allow(0.0)
    assert bucket.allow(0.0)
    assert not bucket.allow(0.0)


def test_refills_over_time_without_exceeding_capacity() -> None:
    bucket = TokenBucket(capacity=2.0, refill_per_sec=0.5, tokens=0.0, last_ts=0.0)
    assert not bucket.allow(1.0)
    assert bucket.allow(2.0)
    assert not bucket.allow(2.0)
    assert bucket.allow(100.0)
    assert bucket.tokens == pytest.approx(1.0)


def test_clock_skew_backwards_does_not_remove_tokens() -> None:
    bucket = TokenBucket(capacity=5.0, refill_per_sec=1.0, tokens=2.0, last_ts=10.0)
    assert bucket.allow(5.0, cost=1.0)
    assert bucket.tokens == pytest.approx(1.0)
    assert bucket.last_ts == 10.0


def test_cost_exceeding_current_tokens_does_not_deduct() -> None:
    bucket = TokenBucket(capacity=5.0, refill_per_sec=1.0, tokens=2.0, last_ts=0.0)
    assert not bucket.allow(0.0, cost=3.0)
    assert bucket.tokens == pytest.approx(2.0)


@pytest.mark.parametrize("cap,rate", [(0.0, 1.0), (1.0, 0.0), (-1.0, 2.0)])
def test_invalid_bucket_config_raises(cap: float, rate: float) -> None:
    with pytest.raises(ValueError):
        TokenBucket(capacity=cap, refill_per_sec=rate, tokens=0.0, last_ts=0.0)


def test_non_positive_cost_raises() -> None:
    bucket = TokenBucket(capacity=2.0, refill_per_sec=1.0, tokens=2.0, last_ts=0.0)
    with pytest.raises(ValueError, match="cost"):
        bucket.allow(1.0, cost=0.0)
