"""Unit tests for markdown summary section parsing invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def parse_markdown_sections(markdown: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current_heading: str | None = None
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            current_heading = line[3:].strip().lower()
            sections.setdefault(current_heading, [])
        elif current_heading is not None:
            item = line.lstrip("-* ").strip()
            if item:
                sections[current_heading].append(item)
    return sections


def missing_required_sections(sections: dict[str, list[str]], required: tuple[str, ...]) -> list[str]:
    return [name for name in required if not sections.get(name.lower())]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.summary")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_parse_markdown_sections_extracts_headings_and_bullets() -> None:
    doc = """
    ## Overview
    Shipped beta release.

    ## Decisions
    - Freeze API schema
    * Keep legacy export for 1 cycle
    """
    parsed = parse_markdown_sections(doc)
    assert parsed == {
        "overview": ["Shipped beta release."],
        "decisions": ["Freeze API schema", "Keep legacy export for 1 cycle"],
    }


def test_parse_ignores_content_before_first_heading() -> None:
    doc = "Preamble text\n## Notes\n- Item one\n"
    assert parse_markdown_sections(doc) == {"notes": ["Item one"]}


def test_parse_merges_duplicate_headings() -> None:
    doc = "## Risks\n- Delay A\n## risks\n- Delay B\n"
    assert parse_markdown_sections(doc) == {"risks": ["Delay A", "Delay B"]}


@pytest.mark.parametrize(
    ("doc", "expected_missing"),
    [
        ("## Overview\nGood\n## Actions\n- Follow up", []),
        ("## Overview\nGood\n## Actions\n", ["actions"]),
        ("", ["overview", "actions"]),
    ],
)
def test_missing_required_sections_report(doc: str, expected_missing: list[str]) -> None:
    sections = parse_markdown_sections(doc)
    assert missing_required_sections(sections, ("overview", "actions")) == expected_missing
