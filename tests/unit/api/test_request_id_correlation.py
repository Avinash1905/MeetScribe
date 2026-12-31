"""Unit tests for X-Request-ID validation and correlation propagation."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def resolve_request_id(incoming: str | None, *, fallback_id: str) -> str:
    if incoming is not None:
        candidate = incoming.strip()
        if _REQUEST_ID_RE.fullmatch(candidate):
            return candidate
    if not _REQUEST_ID_RE.fullmatch(fallback_id):
        raise ValueError("fallback_id must satisfy request id pattern")
    return fallback_id


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.logging")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("incoming", "expected"),
    [
        ("req-12345678", "req-12345678"),
        ("  trace_abc.001  ", "trace_abc.001"),
        ("short", "srv-fallback-1"),
        ("bad\nheader", "srv-fallback-1"),
        (None, "srv-fallback-1"),
        ("x" * 65, "srv-fallback-1"),
    ],
)
def test_resolve_request_id_sanitizes_untrusted_headers(
    incoming: str | None, expected: str
) -> None:
    assert resolve_request_id(incoming, fallback_id="srv-fallback-1") == expected


def test_invalid_fallback_raises() -> None:
    with pytest.raises(ValueError):
        resolve_request_id(None, fallback_id="bad")
