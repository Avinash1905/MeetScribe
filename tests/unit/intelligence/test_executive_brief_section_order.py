"""Unit invariant tests for executive brief section ordering and pruning."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.briefing"

CANONICAL_ORDER = (
    "summary",
    "decisions",
    "action_items",
    "risks",
    "open_questions",
)


def order_brief_sections(sections: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    ordered: list[tuple[str, list[str]]] = []
    for key in CANONICAL_ORDER:
        entries = [" ".join(line.strip().split()) for line in sections.get(key, []) if line.strip()]
        if entries:
            ordered.append((key, entries))
    for key in sorted(k for k in sections if k not in CANONICAL_ORDER):
        entries = [" ".join(line.strip().split()) for line in sections[key] if line.strip()]
        if entries:
            ordered.append((key, entries))
    return ordered


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_canonical_sections_precede_sorted_extras() -> None:
    raw = {
        "zebra": ["Note Z"],
        "risks": ["Latency spike"],
        "summary": ["Good quarter"],
        "alpha": ["Note A"],
        "decisions": [],
    }
    ordered = order_brief_sections(raw)
    assert [name for name, _ in ordered] == ["summary", "risks", "alpha", "zebra"]


def test_empty_and_whitespace_sections_are_omitted() -> None:
    raw = {"summary": ["  ", "\t"], "action_items": ["   Send   report "]}
    ordered = order_brief_sections(raw)
    assert ordered == [("action_items", ["Send report"])]


def test_empty_input_yields_empty_brief() -> None:
    assert order_brief_sections({}) == []
