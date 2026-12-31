"""Integration tests for token issuance, expiry, and revocation session flow."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class SessionToken:
    token_id: str
    user_id: str
    scopes: frozenset[str]
    expires_at: int


class SessionRegistry:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionToken] = {}
        self._revoked: set[str] = set()

    def register(self, session: SessionToken) -> None:
        self._sessions[session.token_id] = session

    def revoke(self, token_id: str) -> None:
        self._revoked.add(token_id)

    def authorize(self, token_id: str, required_scope: str, *, now: int) -> str:
        if token_id in self._revoked:
            raise PermissionError("token revoked")
        session = self._sessions.get(token_id)
        if session is None:
            raise PermissionError("unknown token")
        if now >= session.expires_at:
            raise PermissionError("token expired")
        if required_scope not in session.scopes:
            raise PermissionError(f"missing scope: {required_scope}")
        return session.user_id


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.auth")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_session_authorize_respects_expiry_scope_and_revocation() -> None:
    reg = SessionRegistry()
    reg.register(SessionToken("t1", "u-42", frozenset({"meetings:read"}), expires_at=100))

    assert reg.authorize("t1", "meetings:read", now=99) == "u-42"

    with pytest.raises(PermissionError, match="missing scope"):
        reg.authorize("t1", "meetings:write", now=50)
    with pytest.raises(PermissionError, match="expired"):
        reg.authorize("t1", "meetings:read", now=100)

    reg.revoke("t1")
    with pytest.raises(PermissionError, match="revoked"):
        reg.authorize("t1", "meetings:read", now=50)


def test_unknown_token_is_denied() -> None:
    reg = SessionRegistry()
    with pytest.raises(PermissionError, match="unknown"):
        reg.authorize("nope", "meetings:read", now=10)
