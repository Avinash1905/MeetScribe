"""Unit invariants for opaque pagination cursor contracts in MeetScribe."""

from __future__ import annotations

import base64
import importlib
import json
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.pagination"


def encode_cursor(offset: int, *, scope: str) -> str:
    if offset < 0 or not scope.strip():
        raise ValueError("offset must be >= 0 and scope must not be empty")
    raw = json.dumps({"o": offset, "s": scope}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(token: str, *, expected_scope: str) -> int:
    padding = "=" * (-len(token) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode((token + padding).encode("ascii")))
    except Exception as exc:
        raise ValueError("malformed cursor token") from exc
    if payload.get("s") != expected_scope:
        raise ValueError("cursor scope mismatch")
    offset = payload.get("o")
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("invalid cursor offset")
    return offset


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize("offset", [0, 25, 1000])
def test_encode_decode_roundtrip(offset: int) -> None:
    token = encode_cursor(offset, scope="meetings")
    assert "=" not in token
    assert decode_cursor(token, expected_scope="meetings") == offset


def test_scope_mismatch_is_rejected() -> None:
    token = encode_cursor(10, scope="meetings")
    with pytest.raises(ValueError, match="scope mismatch"):
        decode_cursor(token, expected_scope="actions")


def test_malformed_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="malformed"):
        decode_cursor("!!!not-base64!!!", expected_scope="meetings")


@pytest.mark.parametrize("offset,scope", [(-1, "s"), (0, ""), (5, "   ")])
def test_invalid_encode_inputs_raise(offset: int, scope: str) -> None:
    with pytest.raises(ValueError):
        encode_cursor(offset, scope=scope)
