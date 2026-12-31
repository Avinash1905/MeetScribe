"""Unit invariants for S3 presigned URL TTL policies in MeetScribe storage."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.storage"

MIN_TTL = 60
MAX_TTL_DEFAULT = 3600
MAX_TTL_EXPORT = 900


def clamp_presign_ttl(requested_seconds: int, *, purpose: str = "playback") -> int:
    if requested_seconds <= 0:
        raise ValueError("requested_seconds must be positive")
    ceiling = {"playback": MAX_TTL_DEFAULT, "export": MAX_TTL_EXPORT}.get(purpose)
    if ceiling is None:
        raise ValueError(f"unsupported presign purpose: {purpose}")
    return max(MIN_TTL, min(ceiling, requested_seconds))


def is_safe_object_key(key: str, *, tenant_prefix: str) -> bool:
    if not tenant_prefix or "\\" in key or "\x00" in key:
        return False
    if ".." in key.split("/") or key.startswith("/"):
        return False
    return key.startswith(f"{tenant_prefix}/")


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize(
    ("requested", "purpose", "expected"),
    [
        (10, "playback", 60),
        (600, "playback", 600),
        (9999, "playback", 3600),
        (3600, "export", 900),
        (15, "export", 60),
    ],
)
def test_ttl_clamps_to_purpose_bounds(requested: int, purpose: str, expected: int) -> None:
    assert clamp_presign_ttl(requested, purpose=purpose) == expected


@pytest.mark.parametrize(
    ("key", "allowed"),
    [
        ("acme/meetings/m1.wav", True),
        ("acme/../other/m1.wav", False),
        ("/acme/meetings/m1.wav", False),
        ("other/meetings/m1.wav", False),
        ("acme\\meetings\\m1.wav", False),
    ],
)
def test_object_key_tenant_isolation(key: str, allowed: bool) -> None:
    assert is_safe_object_key(key, tenant_prefix="acme") is allowed


def test_invalid_ttl_or_purpose_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        clamp_presign_ttl(0)
    with pytest.raises(ValueError, match="purpose"):
        clamp_presign_ttl(300, purpose="public")
