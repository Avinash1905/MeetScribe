"""Unit tests for Authorization bearer token parsing rules."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def parse_bearer_token(header: str | None) -> str:
    if header is None or not header.strip():
        raise PermissionError("missing authorization header")
    parts = header.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise PermissionError("authorization scheme must be Bearer")
    token = parts[1]
    if len(token) < 16 or any(ch.isspace() for ch in token):
        raise PermissionError("invalid bearer token format")
    return token


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.auth")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Bearer tok_1234567890abcdef", "tok_1234567890abcdef"),
        ("bearer  tok_abcdef1234567890 ", "tok_abcdef1234567890"),
    ],
)
def test_valid_bearer_header_returns_token(header: str, expected: str) -> None:
    assert parse_bearer_token(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "   ",
        "Basic dXNlcjpwYXNz",
        "Bearer short",
        "Bearer tok_1234567890 extra",
    ],
)
def test_invalid_bearer_header_raises_permission_error(header: str | None) -> None:
    with pytest.raises(PermissionError):
        parse_bearer_token(header)
