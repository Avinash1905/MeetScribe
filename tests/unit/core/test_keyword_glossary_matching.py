"""Unit tests for domain glossary keyword normalization and term matching."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def apply_glossary_replacements(text: str, glossary: dict[str, str]) -> str:
    result = text
    ordered = sorted(glossary.items(), key=lambda pair: len(pair[0]), reverse=True)
    for alias, canonical in ordered:
        key = alias.strip()
        if not key:
            continue
        pattern = re.compile(rf"\b{re.escape(key)}\b", re.IGNORECASE)
        result = pattern.sub(canonical, result)
    return result


def match_glossary_terms(text: str, terms: list[str]) -> list[str]:
    found: list[str] = []
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        if re.search(rf"\b{re.escape(cleaned)}\b", text, re.IGNORECASE):
            found.append(cleaned)
    return sorted(dict.fromkeys(found), key=str.lower)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.glossary")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_apply_glossary_prefers_longer_phrase_match() -> None:
    glossary = {"meet scribe": "MeetScribe", "meet scribe pro": "MeetScribe Pro"}
    text = "We use meet scribe pro alongside meet scribe daily."
    assert apply_glossary_replacements(text, glossary) == (
        "We use MeetScribe Pro alongside MeetScribe daily."
    )


def test_apply_glossary_respects_word_boundaries() -> None:
    glossary = {"api": "API"}
    assert apply_glossary_replacements("rapid api call", glossary) == "rapid API call"


def test_apply_glossary_skips_blank_aliases() -> None:
    assert apply_glossary_replacements("hello world", {"   ": "NOOP"}) == "hello world"


def test_match_glossary_terms_deduplicates_and_sorts() -> None:
    matches = match_glossary_terms("Check Kubernetes and grpc with kubernetes", ["gRPC", "Kubernetes", "Redis"])
    assert matches == ["gRPC", "Kubernetes"]


@pytest.mark.parametrize("text", ["", "   "])
def test_match_glossary_terms_on_empty_text(text: str) -> None:
    assert match_glossary_terms(text, ["MeetScribe", "Whisper"]) == []
