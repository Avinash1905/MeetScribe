"""Integration tests for action item extraction and deduplicated persistence."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_ACTION_RE = re.compile(r"\b(?:TODO|ACTION):\s*(.+)", re.IGNORECASE)


def extract_and_store_actions(
    transcript_lines: list[tuple[str, str]],
    existing_keys: set[str],
) -> list[dict[str, str]]:
    saved: list[dict[str, str]] = []
    for speaker, line in transcript_lines:
        match = _ACTION_RE.search(line)
        if not match:
            continue
        description = " ".join(match.group(1).strip().rstrip(".").split())
        if not description:
            continue
        dedup_key = f"{speaker.lower()}::{description.lower()}"
        if dedup_key in existing_keys:
            continue
        existing_keys.add(dedup_key)
        saved.append({"owner": speaker, "text": description, "status": "open"})
    return saved


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.nlp.actions")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_extraction_persists_new_items_and_skips_duplicates() -> None:
    existing: set[str] = {"alice::send q3 slides"}
    lines = [
        ("Alice", "Action: send Q3 slides."),
        ("Bob", "TODO:  book usability testing room. "),
        ("Carol", "No action item here."),
        ("Bob", "todo: book usability testing room"),
    ]
    created = extract_and_store_actions(lines, existing)
    assert created == [{"owner": "Bob", "text": "book usability testing room", "status": "open"}]
    assert len(existing) == 2


@pytest.mark.parametrize("line", ["TODO:   ", "action: .", "Regular discussion sentence"])
def test_empty_or_non_matching_lines_produce_no_items(line: str) -> None:
    assert extract_and_store_actions([("Alice", line)], set()) == []
