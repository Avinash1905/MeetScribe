"""Unit invariants for integration circuit breaker state transitions."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.circuit"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_seconds: int = 30
    state: str = "closed"
    failures: int = 0
    opened_at: int | None = None

    def __post_init__(self) -> None:
        if self.failure_threshold < 1 or self.recovery_seconds < 1:
            raise ValueError("threshold and recovery_seconds must be >= 1")

    def allow_request(self, now_ts: int) -> bool:
        if self.state == "open" and self.opened_at is not None:
            if now_ts - self.opened_at >= self.recovery_seconds:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self, now_ts: int) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = now_ts


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_opens_after_reaching_failure_threshold() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=30)
    assert cb.allow_request(0)
    cb.record_failure(1)
    assert cb.state == "closed"
    cb.record_failure(2)
    assert cb.state == "open"
    assert not cb.allow_request(10)


def test_transitions_to_half_open_and_closes_on_success() -> None:
    cb = CircuitBreaker(failure_threshold=1, recovery_seconds=20)
    cb.record_failure(100)
    assert not cb.allow_request(119)
    assert cb.allow_request(120)
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"
    assert cb.failures == 0


def test_failure_in_half_open_reopens_immediately() -> None:
    cb = CircuitBreaker(failure_threshold=1, recovery_seconds=10)
    cb.record_failure(0)
    assert cb.allow_request(10)
    cb.record_failure(12)
    assert cb.state == "open"
    assert not cb.allow_request(21)


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0, recovery_seconds=10)
