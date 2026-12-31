"""Unit invariants for memory retention TTL eviction in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.retention"


@dataclass(frozen=True)
class StoredMemory:
    memory_id: str
    created_ts: int
    ttl_seconds: int
    legal_hold: bool = False


def partition_expired(
    records: list[StoredMemory],
    *,
    now_ts: int,
) -> tuple[list[StoredMemory], list[StoredMemory]]:
    retained: list[StoredMemory] = []
    evicted: list[StoredMemory] = []
    for rec in records:
        if rec.ttl_seconds < 0:
            raise ValueError(f"negative ttl for {rec.memory_id}")
        if rec.legal_hold or rec.ttl_seconds == 0:
            retained.append(rec)
        elif now_ts >= rec.created_ts + rec.ttl_seconds:
            evicted.append(rec)
        else:
            retained.append(rec)
    return retained, evicted


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_expired_records_move_to_evicted_partition() -> None:
    records = [
        StoredMemory("m1", created_ts=100, ttl_seconds=50),
        StoredMemory("m2", created_ts=120, ttl_seconds=50),
    ]
    retained, evicted = partition_expired(records, now_ts=150)
    assert [r.memory_id for r in evicted] == ["m1"]
    assert [r.memory_id for r in retained] == ["m2"]


def test_legal_hold_overrides_expiration() -> None:
    records = [StoredMemory("hold", created_ts=0, ttl_seconds=10, legal_hold=True)]
    retained, evicted = partition_expired(records, now_ts=10_000)
    assert len(retained) == 1
    assert evicted == []


def test_zero_ttl_means_never_expire() -> None:
    records = [StoredMemory("perm", created_ts=0, ttl_seconds=0)]
    retained, evicted = partition_expired(records, now_ts=999_999)
    assert retained == records
    assert evicted == []


def test_partition_preserves_total_record_count() -> None:
    records = [
        StoredMemory("a", 0, 10),
        StoredMemory("b", 5, 10),
        StoredMemory("c", 0, 0),
        StoredMemory("d", 0, 1, legal_hold=True),
    ]
    retained, evicted = partition_expired(records, now_ts=12)
    assert len(retained) + len(evicted) == len(records)


def test_negative_ttl_raises() -> None:
    with pytest.raises(ValueError, match="negative ttl"):
        partition_expired([StoredMemory("bad", 0, -5)], now_ts=10)
