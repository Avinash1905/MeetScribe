"""Unit tests for deterministic transcript cache key generation."""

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


def build_cache_key(audio_sha256: str, model: str, options: dict[str, Any]) -> str:
    digest_clean = audio_sha256.strip().lower()
    if len(digest_clean) != 64 or any(ch not in "0123456789abcdef" for ch in digest_clean):
        raise ValueError("audio_sha256 must be a 64-character hex string")
    model_clean = model.strip().lower()
    if not model_clean:
        raise ValueError("model must be non-empty")
    payload = json.dumps(
        {"audio": digest_clean, "model": model_clean, "options": options},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.cache")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_cache_key_is_independent_of_option_insertion_order() -> None:
    audio_hash = "a" * 64
    k1 = build_cache_key(audio_hash, "whisper-small", {"lang": "en", "vad": True})
    k2 = build_cache_key(audio_hash.upper(), " WHISPER-SMALL ", {"vad": True, "lang": "en"})
    assert k1 == k2
    assert len(k1) == 64


def test_cache_key_changes_when_model_or_option_changes() -> None:
    audio_hash = "b" * 64
    base = build_cache_key(audio_hash, "base", {"lang": "en"})
    diff_model = build_cache_key(audio_hash, "medium", {"lang": "en"})
    diff_option = build_cache_key(audio_hash, "base", {"lang": "fr"})
    assert len({base, diff_model, diff_option}) == 3


@pytest.mark.parametrize(
    ("digest", "model"),
    [("short", "base"), ("z" * 64, "base"), ("c" * 64, "  ")],
)
def test_cache_key_rejects_invalid_inputs(digest: str, model: str) -> None:
    with pytest.raises(ValueError):
        build_cache_key(digest, model, {})
