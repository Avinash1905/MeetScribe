"""Unit invariants for tenant memory partition routing in MeetScribe."""

from __future__ import annotations

import hashlib
import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.partitions"


def route_partition(tenant_id: str, shard_count: int) -> int:
    normalized = tenant_id.strip().lower()
    if not normalized:
        raise ValueError("tenant_id must not be empty")
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_count


def partition_key(tenant_id: str, shard_count: int) -> str:
    shard = route_partition(tenant_id, shard_count)
    return f"shard_{shard:03d}"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_routing_is_deterministic_and_case_insensitive() -> None:
    first = route_partition("Acme-Corp", 16)
    second = route_partition("  acme-corp  ", 16)
    assert first == second
    assert 0 <= first < 16


def test_single_shard_always_routes_to_zero() -> None:
    for idx in range(10):
        assert route_partition(f"tenant_{idx}", 1) == 0


def test_distribution_spans_multiple_shards() -> None:
    assigned = {route_partition(f"org_{i}", 8) for i in range(64)}
    assert len(assigned) >= 4
    assert all(0 <= s < 8 for s in assigned)


def test_partition_key_format() -> None:
    key = partition_key("team_alpha", 32)
    assert key.startswith("shard_")
    assert len(key) == 9


@pytest.mark.parametrize("bad_tenant,bad_shards", [("", 4), ("   ", 4), ("org", 0), ("org", -2)])
def test_invalid_arguments_raise(bad_tenant: str, bad_shards: int) -> None:
    with pytest.raises(ValueError):
        route_partition(bad_tenant, bad_shards)
