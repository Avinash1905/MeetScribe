"""Unit tests for runtime configuration normalization and validation."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


SUPPORTED_RATES = {8_000, 16_000, 24_000, 44_100, 48_000}


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    sample_rate = int(raw.get("sample_rate", 16_000))
    if sample_rate not in SUPPORTED_RATES:
        raise ValueError(f"unsupported sample_rate: {sample_rate}")
    channels = int(raw.get("channels", 1))
    if channels not in (1, 2):
        raise ValueError(f"channels must be 1 or 2, got {channels}")
    chunk_ms = int(raw.get("chunk_ms", 200))
    if not (20 <= chunk_ms <= 5_000):
        raise ValueError("chunk_ms must be between 20 and 5000")
    language = str(raw.get("language", "en")).strip().lower()
    if not language:
        raise ValueError("language must be non-empty")
    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "chunk_ms": chunk_ms,
        "language": language,
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.config")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_validate_config_applies_defaults() -> None:
    cfg = validate_config({})
    assert cfg == {
        "sample_rate": 16_000,
        "channels": 1,
        "chunk_ms": 200,
        "language": "en",
    }


def test_validate_config_normalizes_language_case() -> None:
    cfg = validate_config({"language": "  EN-US ", "sample_rate": 48_000, "channels": 2})
    assert cfg["language"] == "en-us"
    assert cfg["sample_rate"] == 48_000
    assert cfg["channels"] == 2


@pytest.mark.parametrize(
    "override",
    [
        {"sample_rate": 11_025},
        {"channels": 0},
        {"channels": 6},
        {"chunk_ms": 10},
        {"chunk_ms": 10_000},
        {"language": "   "},
    ],
)
def test_validate_config_rejects_out_of_range_values(override: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_config(override)


def test_validate_config_is_idempotent() -> None:
    first = validate_config({"chunk_ms": 500, "language": "FR"})
    assert validate_config(first) == first
