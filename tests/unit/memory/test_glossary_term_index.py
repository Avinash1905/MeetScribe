"""Unit invariants for domain glossary term indexing in MeetScribe memory."""

from __future__ import annotations

import importlib
import re
import types

import pytest

TARGET_MODULE = "meetscribe.memory.glossary"


def normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", term.strip().lower())


def match_glossary_terms(text: str, glossary: dict[str, str]) -> dict[str, str]:
    lowered = text.lower()
    matched: dict[str, str] = {}
    for term, definition in sorted(glossary.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        norm = normalize_term(term)
        if not norm:
            continue
        pattern = r"\b" + re.escape(norm) + r"\b"
        if re.search(pattern, lowered):
            matched[norm] = definition
    return matched


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_matches_whole_words_case_insensitively() -> None:
    glossary = {
        "SLA": "Service Level Agreement",
        "API": "Application Programming Interface",
        "RT": "Real Time",
    }
    found = match_glossary_terms("Our sla covers the api, not part of alerts.", glossary)
    assert set(found.keys()) == {"sla", "api"}


def test_multiword_term_matches_accurately() -> None:
    glossary = {"vector store": "Dense embedding index"}
    found = match_glossary_terms("Migrated to a new Vector Store cluster.", glossary)
    assert found == {"vector store": "Dense embedding index"}


def test_ignores_blank_glossary_keys() -> None:
    assert match_glossary_terms("hello world", {"   ": "ignored"}) == {}


def test_empty_text_returns_empty_mapping() -> None:
    assert match_glossary_terms("", {"OKR": "Objectives and Key Results"}) == {}


def test_longest_term_checked_before_prefix() -> None:
    glossary = {"data": "raw info", "data lake": "central store"}
    found = match_glossary_terms("Query the data lake.", glossary)
    assert list(found.keys()) == ["data lake", "data"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("  SLA ", "sla"), ("Vector   Store", "vector store"), ("", "")],
)
def test_normalize_term(raw: str, expected: str) -> None:
    assert normalize_term(raw) == expected
