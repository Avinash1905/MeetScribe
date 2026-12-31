"""Thread-safe LRU/TTL cache and deterministic content hashing helpers."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass(slots=True)
class CacheStats:
    """Operational telemetry snapshot for an :class:`LRUTTLCache`."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    size: int = 0

    @property
    def hit_rate(self) -> float:
        """Ratio of cache hits to total lookups in ``[0.0, 1.0]``."""
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total

    def to_dict(self) -> dict[str, int | float]:
        """Serialize cache stats as a dictionary."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "size": self.size,
            "hit_rate": round(self.hit_rate, 4),
        }


@dataclass(slots=True)
class _CacheEntry(Generic[V]):
    value: V
    expires_at: float


class LRUTTLCache(Generic[K, V]):
    """In-memory cache enforcing both maximum entry count (LRU) and TTL expiry."""

    def __init__(
        self,
        *,
        max_entries: int = 256,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[K, _CacheEntry[V]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def get(self, key: K, default: V | None = None) -> V | None:
        """Retrieve a cached value if present and unexpired, updating LRU order."""
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return default
            if now >= entry.expires_at:
                del self._store[key]
                self._expirations += 1
                self._misses += 1
                return default
            self._store.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: K, value: V, *, ttl_seconds: float | None = None) -> None:
        """Insert or update a cached item with an optional per-entry TTL."""
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        expires_at = self._clock() + ttl
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
                self._evictions += 1

    def get_or_compute(
        self,
        key: K,
        factory: Callable[[], V],
        *,
        ttl_seconds: float | None = None,
    ) -> V:
        """Return cached value for ``key`` or compute, store, and return it."""
        sentinel = object()
        cached = self.get(key, sentinel)  # type: ignore[arg-type]
        if cached is not sentinel:
            return cached  # type: ignore[return-value]
        value = factory()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value

    def delete(self, key: K) -> bool:
        """Delete a single entry, returning True if it was present."""
        with self._lock:
            return self._store.pop(key, None) is not None

    def purge_expired(self) -> int:
        """Eagerly remove all expired entries and return the count purged."""
        now = self._clock()
        removed = 0
        with self._lock:
            expired_keys = [k for k, entry in self._store.items() if now >= entry.expires_at]
            for key in expired_keys:
                del self._store[key]
                removed += 1
            self._expirations += removed
        return removed

    def clear(self) -> None:
        """Drop all cached entries without resetting historical counters."""
        with self._lock:
            self._store.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of hit/miss/eviction metrics and current size."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._store),
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


def hash_bytes(data: bytes, *, algorithm: str = "sha256") -> str:
    """Compute a hex digest for raw bytes."""
    hasher = hashlib.new(algorithm)
    hasher.update(data)
    return hasher.hexdigest()


def hash_text(text: str, *, algorithm: str = "sha256") -> str:
    """Compute a hex digest for UTF-8 encoded text."""
    return hash_bytes(text.encode("utf-8"), algorithm=algorithm)


def hash_payload(payload: Any, *, algorithm: str = "sha256") -> str:
    """Compute a deterministic digest for any JSON-serializable structure."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hash_text(canonical, algorithm=algorithm)


def hash_file(path: str | Path, *, algorithm: str = "sha256", chunk_size: int = 65536) -> str:
    """Stream-hash a file on disk without loading it fully into memory."""
    hasher = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_cache_key(*parts: Any, namespace: str = "meetscribe") -> str:
    """Derive a stable namespaced cache key from arbitrary components."""
    return f"{namespace}:{hash_payload(parts)}"
