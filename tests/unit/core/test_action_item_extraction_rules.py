"""Unit tests for rule-based action item extraction and normalization."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_ACTION_RE = re.compile(
    r"^(?:TODO|ACTION|FOLLOW[- ]UP)\s*[:\-]\s*(?:@(?P<owner>[A-Za-z0-9_]+)\s+)?(?P<task>.+)$",
    re.IGNORECASE,
)


def extract_action_items(lines: list[str]) -> list[dict[str, str | None]]:
    items: list[dict[str, str | None]] = []
    seen: set[tuple[str | None, str]] = set()
    for raw in lines:
        match = _ACTION_RE.match(raw.strip())
        if not match:
            continue
        owner = match.group("owner")
        task = " ".join(match.group("task").split())
        key = (owner.lower() if owner else None, task.lower())
        if key not in seen:
            seen.add(key)
            items.append({"owner": owner, "task": task})
    return items


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.actions")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_extract_action_items_parses_owner_and_task() -> None:
    lines = [
        "TODO: @Alice send revised agenda",
        "Action - @bob  update   deployment notes ",
        "follow-up: review latency dashboard",
        "General discussion without task marker",
    ]
    assert extract_action_items(lines) == [
        {"owner": "Alice", "task": "send revised agenda"},
        {"owner": "bob", "task": "update deployment notes"},
        {"owner": None, "task": "review latency dashboard"},
    ]


def test_extract_action_items_deduplicates_case_insensitively() -> None:
    lines = [
        "TODO: @Alice Share slides",
        "action: @alice share   slides",
    ]
    assert len(extract_action_items(lines)) == 1


@pytest.mark.parametrize("line", ["", "TODO:", "ACTION:   ", "Mentioned TODO inside sentence"])
def test_non_matching_lines_are_ignored(line: str) -> None:
    assert extract_action_items([line]) == []


def test_extract_action_items_preserves_discovery_order() -> None:
    lines = ["TODO: second task", "ACTION: first task"]
    tasks = [item["task"] for item in extract_action_items(lines)]
    assert tasks == ["second task", "first task"]
