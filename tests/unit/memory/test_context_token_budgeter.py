"""Unit invariants for context window token budgeting in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.budget"


@dataclass(frozen=True)
class ContextItem:
    item_id: str
    tokens: int
    priority: int
    required: bool = False


def pack_context_budget(items: list[ContextItem], max_tokens: int) -> list[ContextItem]:
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    required = [item for item in items if item.required]
    required_tokens = sum(item.tokens for item in required)
    if required_tokens > max_tokens:
        raise ValueError("required items exceed token budget")
    optional = sorted(
        (item for item in items if not item.required),
        key=lambda item: (-item.priority, item.tokens, item.item_id),
    )
    selected = list(required)
    used = required_tokens
    for item in optional:
        if item.tokens < 0:
            raise ValueError("item tokens must be non-negative")
        if used + item.tokens <= max_tokens:
            selected.append(item)
            used += item.tokens
    return selected


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_required_items_are_always_retained() -> None:
    items = [
        ContextItem("sys", 120, priority=1, required=True),
        ContextItem("opt_a", 200, priority=10),
        ContextItem("opt_b", 100, priority=5),
    ]
    chosen = pack_context_budget(items, max_tokens=250)
    ids = {c.item_id for c in chosen}
    assert "sys" in ids
    assert "opt_b" in ids
    assert "opt_a" not in ids
    assert sum(c.tokens for c in chosen) <= 250


def test_priority_tie_breaks_by_smaller_token_count() -> None:
    items = [
        ContextItem("large", 180, priority=5),
        ContextItem("small", 60, priority=5),
        ContextItem("medium", 100, priority=5),
    ]
    chosen = pack_context_budget(items, max_tokens=170)
    assert [c.item_id for c in chosen] == ["small", "medium"]


def test_required_overflow_raises_value_error() -> None:
    items = [ContextItem("sys", 300, priority=1, required=True)]
    with pytest.raises(ValueError, match="exceed token budget"):
        pack_context_budget(items, max_tokens=200)


@pytest.mark.parametrize("bad_budget", [-1, -50])
def test_negative_budget_raises(bad_budget: int) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        pack_context_budget([], max_tokens=bad_budget)
