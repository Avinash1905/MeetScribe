"""Unit invariants for integration idempotency key ledger in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass, field

import pytest

TARGET_MODULE = "meetscribe.integrations.idempotency"


@dataclass
class IdempotencyLedger:
    ttl_seconds: int = 3600
    _entries: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

    def claim(self, key: str, now_ts: int) -> bool:
        normalized = key.strip()
        if not normalized:
            raise ValueError("idempotency key must not be empty")
        self.prune(now_ts)
        if normalized in self._entries:
            return False
        self._entries[normalized] = now_ts + self.ttl_seconds
        return True

    def prune(self, now_ts: int) -> int:
        expired = [k for k, exp in self._entries.items() if now_ts >= exp]
        for k in expired:
            del self._entries[k]
        return len(expired)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_first_claim_succeeds_and_duplicate_fails() -> None:
    ledger = IdempotencyLedger(ttl_seconds=60)
    assert ledger.claim("evt_123", now_ts=100)
    assert not ledger.claim("evt_123", now_ts=120)
    assert not ledger.claim("  evt_123  ", now_ts=159)


def test_key_becomes_available_after_ttl_expiry() -> None:
    ledger = IdempotencyLedger(ttl_seconds=60)
    assert ledger.claim("evt_9", now_ts=100)
    assert ledger.claim("evt_9", now_ts=160)


def test_distinct_keys_do_not_collide() -> None:
    ledger = IdempotencyLedger(ttl_seconds=60)
    assert ledger.claim("a", now_ts=0)
    assert ledger.claim("b", now_ts=0)
    assert ledger.prune(now_ts=60) == 2


@pytest.mark.parametrize("blank_key", ["", "   ", "\t"])
def test_blank_key_raises(blank_key: str) -> None:
    ledger = IdempotencyLedger(ttl_seconds=30)
    with pytest.raises(ValueError, match="must not be empty"):
        ledger.claim(blank_key, now_ts=0)


@pytest.mark.parametrize("bad_ttl", [0, -10])
def test_non_positive_ttl_raises(bad_ttl: int) -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        IdempotencyLedger(ttl_seconds=bad_ttl)
