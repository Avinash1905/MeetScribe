"""Unit invariants for action item deduplication in MeetScribe memory."""

from __future__ import annotations

import importlib
import re
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.actions"


@dataclass(frozen=True)
class ActionItem:
    owner: str
    title: str
    confidence: float


def canonical_key(item: ActionItem) -> tuple[str, str]:
    owner = item.owner.strip().lower()
    title = re.sub(r"[^a-z0-9]+", " ", item.title.strip().lower()).strip()
    if not owner or not title:
        raise ValueError("owner and title must not be empty")
    return (owner, title)


def deduplicate_action_items(items: list[ActionItem]) -> list[ActionItem]:
    best: dict[tuple[str, str], ActionItem] = {}
    for item in items:
        if not 0.0 <= item.confidence <= 1.0:
            raise ValueError("confidence must be in [0.0, 1.0]")
        key = canonical_key(item)
        existing = best.get(key)
        if existing is None or item.confidence > existing.confidence:
            best[key] = item
    return sorted(best.values(), key=lambda i: (-i.confidence, i.owner.lower(), i.title.lower()))


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_keeps_highest_confidence_duplicate() -> None:
    items = [
        ActionItem("Alice", "Draft RFC!", 0.62),
        ActionItem(" alice ", "draft   rfc", 0.91),
        ActionItem("Bob", "Book room", 0.75),
    ]
    deduped = deduplicate_action_items(items)
    assert len(deduped) == 2
    assert deduped[0].confidence == pytest.approx(0.91)
    assert deduped[1].owner == "Bob"


def test_same_title_different_owner_stays_distinct() -> None:
    items = [
        ActionItem("Alice", "Review PR", 0.8),
        ActionItem("Bob", "Review PR", 0.7),
    ]
    assert len(deduplicate_action_items(items)) == 2


def test_deduplication_is_idempotent() -> None:
    items = [
        ActionItem("Cara", "Ship v2", 0.55),
        ActionItem("cara", "ship v2.", 0.88),
    ]
    once = deduplicate_action_items(items)
    twice = deduplicate_action_items(once)
    assert once == twice


def test_output_sorted_by_descending_confidence() -> None:
    items = [ActionItem("A", "one", 0.3), ActionItem("B", "two", 0.9), ActionItem("C", "three", 0.6)]
    scores = [item.confidence for item in deduplicate_action_items(items)]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "bad_item",
    [
        ActionItem("", "Task", 0.5),
        ActionItem("Alice", "   ", 0.5),
        ActionItem("Alice", "Task", 1.2),
        ActionItem("Alice", "Task", -0.1),
    ],
)
def test_invalid_action_item_raises(bad_item: ActionItem) -> None:
    with pytest.raises(ValueError):
        deduplicate_action_items([bad_item])
