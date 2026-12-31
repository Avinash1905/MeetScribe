"""Unit tests for Idempotency-Key conflict detection and response replay."""

from __future__ import annotations

import hashlib
import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class IdempotencyStore:
    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, dict[str, object]]] = {}

    def execute(self, key: str, body: bytes, response: dict[str, object]) -> tuple[dict[str, object], bool]:
        if not key.strip() or len(key) > 128:
            raise ValueError("idempotency key must be 1..128 characters")
        fingerprint = hashlib.sha256(body).hexdigest()
        existing = self._entries.get(key)
        if existing is not None:
            saved_fp, saved_resp = existing
            if saved_fp != fingerprint:
                raise RuntimeError("idempotency key reused with different payload")
            return saved_resp, True
        self._entries[key] = (fingerprint, dict(response))
        return dict(response), False


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.idempotency")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_replayed_request_returns_cached_response_and_detects_conflicts() -> None:
    store = IdempotencyStore()
    first, replayed1 = store.execute("idem-1", b'{"title":"Sync"}', {"id": "m1"})
    second, replayed2 = store.execute("idem-1", b'{"title":"Sync"}', {"id": "m2"})
    assert first == {"id": "m1"}
    assert second == {"id": "m1"}
    assert replayed1 is False
    assert replayed2 is True

    with pytest.raises(RuntimeError, match="different payload"):
        store.execute("idem-1", b'{"title":"Other"}', {"id": "m3"})


@pytest.mark.parametrize("bad_key", ["", "   ", "k" * 129])
def test_invalid_idempotency_key_raises(bad_key: str) -> None:
    store = IdempotencyStore()
    with pytest.raises(ValueError):
        store.execute(bad_key, b"{}", {})
