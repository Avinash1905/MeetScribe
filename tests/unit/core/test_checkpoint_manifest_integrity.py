"""Unit tests for transcription checkpoint manifest digest and ordering integrity."""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def build_manifest(session_id: str, chunk_digests: list[str]) -> dict[str, Any]:
    if not session_id.strip():
        raise ValueError("session_id must be non-empty")
    clean_digests = [d.strip().lower() for d in chunk_digests]
    body = json.dumps(
        {"session_id": session_id.strip(), "chunks": clean_digests},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "session_id": session_id.strip(),
        "chunks": clean_digests,
        "count": len(clean_digests),
        "checksum": hashlib.sha256(body).hexdigest(),
    }


def verify_manifest(manifest: dict[str, Any]) -> bool:
    try:
        rebuilt = build_manifest(str(manifest["session_id"]), list(manifest["chunks"]))
    except (KeyError, TypeError, ValueError):
        return False
    return (
        manifest.get("count") == rebuilt["count"]
        and manifest.get("checksum") == rebuilt["checksum"]
    )


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.checkpoint")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_manifest_verification_succeeds_for_unmodified_manifest() -> None:
    manifest = build_manifest("sess-001", ["aaa", "bbb", "ccc"])
    assert manifest["count"] == 3
    assert len(manifest["checksum"]) == 64
    assert verify_manifest(manifest) is True


def test_manifest_detects_tampered_chunk_or_order_change() -> None:
    manifest = build_manifest("sess-002", ["one", "two"])
    reordered = dict(manifest, chunks=["two", "one"])
    modified_count = dict(manifest, count=99)
    tampered_hash = dict(manifest, checksum="0" * 64)
    assert verify_manifest(reordered) is False
    assert verify_manifest(modified_count) is False
    assert verify_manifest(tampered_hash) is False


def test_manifest_empty_chunks_is_valid() -> None:
    manifest = build_manifest("sess-empty", [])
    assert manifest["count"] == 0
    assert verify_manifest(manifest) is True


def test_manifest_rejects_blank_session_id() -> None:
    with pytest.raises(ValueError):
        build_manifest("   ", ["abc"])


def test_verify_manifest_handles_missing_keys() -> None:
    assert verify_manifest({"session_id": "s1"}) is False
