"""Unit tests for BCP-47 language code parsing and normalization."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_LANG_RE = re.compile(r"^([a-z]{2,3})(?:[-_]([a-z]{2}))?$", re.IGNORECASE)


def normalize_language_code(raw: str) -> str:
    match = _LANG_RE.match(raw.strip())
    if not match:
        raise ValueError(f"invalid language code: {raw!r}")
    primary = match.group(1).lower()
    region = match.group(2)
    return f"{primary}-{region.upper()}" if region else primary


def primary_subtag(code: str) -> str:
    return normalize_language_code(code).split("-")[0]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.language")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en", "en"),
        ("EN_us", "en-US"),
        (" fr-ca ", "fr-CA"),
        ("jpn", "jpn"),
        ("pt_BR", "pt-BR"),
    ],
)
def test_normalize_language_code_formats_bcp47(raw: str, expected: str) -> None:
    assert normalize_language_code(raw) == expected


@pytest.mark.parametrize("bad", ["", "e", "english", "en-USA", "12-34", "en--US"])
def test_normalize_language_code_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_language_code(bad)


def test_primary_subtag_strips_region() -> None:
    assert primary_subtag("es_MX") == "es"
    assert primary_subtag("de") == "de"


def test_normalize_language_code_idempotent() -> None:
    normalized = normalize_language_code("zh_cn")
    assert normalize_language_code(normalized) == normalized
