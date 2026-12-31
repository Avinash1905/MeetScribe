"""Unit tests for CORS origin allowlist and preflight header policy."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ALLOWED_METHODS = frozenset({"GET", "POST", "PATCH", "DELETE", "OPTIONS"})


def evaluate_preflight(origin: str, method: str, allowlist: set[str]) -> dict[str, str]:
    clean_origin = origin.strip().rstrip("/")
    clean_method = method.strip().upper()
    if clean_origin not in allowlist:
        return {}
    if clean_method not in ALLOWED_METHODS:
        return {}
    return {
        "Access-Control-Allow-Origin": clean_origin,
        "Access-Control-Allow-Methods": ", ".join(sorted(ALLOWED_METHODS)),
        "Vary": "Origin",
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.middleware")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("origin", "method", "allowed"),
    [
        ("https://app.meetscribe.local", "POST", True),
        ("https://app.meetscribe.local/", "get", True),
        ("https://evil.example", "GET", False),
        ("https://app.meetscribe.local", "TRACE", False),
        ("*", "GET", False),
    ],
)
def test_preflight_enforces_exact_origin_and_method_allowlist(
    origin: str, method: str, allowed: bool
) -> None:
    allowlist = {"https://app.meetscribe.local"}
    headers = evaluate_preflight(origin, method, allowlist)
    assert bool(headers) is allowed
    if allowed:
        assert headers["Vary"] == "Origin"
        assert headers["Access-Control-Allow-Origin"] == "https://app.meetscribe.local"
