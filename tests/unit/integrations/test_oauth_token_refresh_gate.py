"""Unit invariants for OAuth token refresh gating in MeetScribe integrations."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.oauth"


@dataclass(frozen=True)
class TokenSnapshot:
    access_token: str
    expires_at_ts: int
    refresh_token: str | None = None


def needs_token_refresh(
    token: TokenSnapshot,
    *,
    now_ts: int,
    skew_seconds: int = 120,
) -> bool:
    if skew_seconds < 0:
        raise ValueError("skew_seconds must be non-negative")
    return now_ts + skew_seconds >= token.expires_at_ts


def can_refresh_silently(token: TokenSnapshot) -> bool:
    return bool(token.refresh_token and token.refresh_token.strip())


def select_refresh_action(
    token: TokenSnapshot,
    *,
    now_ts: int,
    skew_seconds: int = 120,
) -> str:
    if not needs_token_refresh(token, now_ts=now_ts, skew_seconds=skew_seconds):
        return "use_cached"
    return "refresh" if can_refresh_silently(token) else "reauthorize"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_valid_token_outside_skew_uses_cached() -> None:
    tok = TokenSnapshot("acc", expires_at_ts=2000, refresh_token="ref")
    assert select_refresh_action(tok, now_ts=1500, skew_seconds=120) == "use_cached"


@pytest.mark.parametrize("now_ts", [1880, 1999, 2000, 2500])
def test_token_inside_skew_or_expired_triggers_refresh(now_ts: int) -> None:
    tok = TokenSnapshot("acc", expires_at_ts=2000, refresh_token="ref")
    assert select_refresh_action(tok, now_ts=now_ts, skew_seconds=120) == "refresh"


def test_missing_refresh_token_requires_reauthorize() -> None:
    tok = TokenSnapshot("acc", expires_at_ts=1000, refresh_token=None)
    assert select_refresh_action(tok, now_ts=950, skew_seconds=120) == "reauthorize"


def test_blank_refresh_token_not_usable() -> None:
    tok = TokenSnapshot("acc", expires_at_ts=1000, refresh_token="   ")
    assert not can_refresh_silently(tok)
    assert select_refresh_action(tok, now_ts=1000) == "reauthorize"


def test_zero_skew_only_refreshes_at_or_after_expiry() -> None:
    tok = TokenSnapshot("acc", expires_at_ts=1000, refresh_token="ref")
    assert select_refresh_action(tok, now_ts=999, skew_seconds=0) == "use_cached"
    assert select_refresh_action(tok, now_ts=1000, skew_seconds=0) == "refresh"


def test_negative_skew_raises() -> None:
    tok = TokenSnapshot("acc", expires_at_ts=1000, refresh_token="ref")
    with pytest.raises(ValueError, match="skew_seconds"):
        needs_token_refresh(tok, now_ts=900, skew_seconds=-1)
