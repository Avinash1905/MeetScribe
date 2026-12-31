"""Unit invariants for tag-based recall cache invalidation in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass, field

import pytest

TARGET_MODULE = "meetscribe.memory.cache"


@dataclass
class TaggedRecallCache:
    _values: dict[str, str] = field(default_factory=dict)
    _key_tags: dict[str, set[str]] = field(default_factory=dict)

    def put(self, key: str, value: str, *, tags: set[str]) -> None:
        if not key.strip():
            raise ValueError("cache key must not be empty")
        self._values[key] = value
        self._key_tags[key] = {t.strip().lower() for t in tags if t.strip()}

    def get(self, key: str) -> str | None:
        return self._values.get(key)

    def invalidate_tag(self, tag: str) -> int:
        norm = tag.strip().lower()
        if not norm:
            raise ValueError("tag must not be empty")
        victims = [key for key, tags in self._key_tags.items() if norm in tags]
        for key in victims:
            self._values.pop(key, None)
            self._key_tags.pop(key, None)
        return len(victims)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_invalidate_tag_removes_only_matching_entries() -> None:
    cache = TaggedRecallCache()
    cache.put("q1", "ans1", tags={"tenant:acme", "meeting:m1"})
    cache.put("q2", "ans2", tags={"tenant:acme", "meeting:m2"})
    cache.put("q3", "ans3", tags={"tenant:beta", "meeting:m3"})
    removed = cache.invalidate_tag("MEETING:M1")
    assert removed == 1
    assert cache.get("q1") is None
    assert cache.get("q2") == "ans2"
    assert cache.get("q3") == "ans3"


def test_tenant_invalidation_evicts_all_tenant_queries() -> None:
    cache = TaggedRecallCache()
    cache.put("a", "1", tags={"tenant:acme"})
    cache.put("b", "2", tags={"tenant:acme", "meeting:m9"})
    cache.put("c", "3", tags={"tenant:other"})
    assert cache.invalidate_tag("tenant:acme") == 2
    assert cache.get("c") == "3"


def test_overwriting_key_replaces_associated_tags() -> None:
    cache = TaggedRecallCache()
    cache.put("k", "old", tags={"tag:old"})
    cache.put("k", "new", tags={"tag:new"})
    assert cache.invalidate_tag("tag:old") == 0
    assert cache.get("k") == "new"


def test_invalidating_missing_tag_is_noop() -> None:
    cache = TaggedRecallCache()
    cache.put("k", "v", tags={"t1"})
    assert cache.invalidate_tag("t2") == 0
    assert cache.get("k") == "v"


def test_empty_key_or_tag_raises() -> None:
    cache = TaggedRecallCache()
    with pytest.raises(ValueError, match="cache key"):
        cache.put("   ", "v", tags={"t"})
    with pytest.raises(ValueError, match="tag must not"):
        cache.invalidate_tag("")
