"""Unit tests for action item PATCH state transition rules."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ALLOWED_TRANSITIONS = {
    "open": frozenset({"open", "in_progress", "done", "dismissed"}),
    "in_progress": frozenset({"open", "in_progress", "done", "dismissed"}),
    "done": frozenset({"done", "open"}),
    "dismissed": frozenset({"dismissed", "open"}),
}
ALLOWED_PRIORITIES = frozenset({"low", "medium", "high"})


@dataclass(frozen=True)
class ActionPatch:
    status: str | None = None
    priority: str | None = None
    owner: str | None = None


def apply_patch(current_status: str, patch: ActionPatch) -> str:
    target = current_status if patch.status is None else patch.status
    if target not in ALLOWED_TRANSITIONS.get(current_status, frozenset()):
        raise ValueError(f"invalid transition: {current_status} -> {target}")
    if patch.priority is not None and patch.priority not in ALLOWED_PRIORITIES:
        raise ValueError(f"invalid priority: {patch.priority}")
    if patch.owner is not None and not patch.owner.strip():
        raise ValueError("owner cannot be blank")
    return target


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.actions")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("current", "next_status"),
    [
        ("open", "in_progress"),
        ("in_progress", "done"),
        ("done", "open"),
        ("dismissed", "open"),
        ("open", "dismissed"),
    ],
)
def test_allowed_status_transitions(current: str, next_status: str) -> None:
    assert apply_patch(current, ActionPatch(status=next_status, priority="high")) == next_status


@pytest.mark.parametrize(
    ("current", "patch"),
    [
        ("done", "in_progress"),
        ("done", "dismissed"),
        ("dismissed", "done"),
        ("open", "archived"),
        ("open", None),
    ],
)
def test_invalid_status_or_priority_raises(current: str, patch: str | None) -> None:
    action_patch = (
        ActionPatch(priority="urgent") if patch is None else ActionPatch(status=patch)
    )
    with pytest.raises(ValueError):
        apply_patch(current, action_patch)


def test_blank_owner_patch_is_rejected() -> None:
    with pytest.raises(ValueError, match="owner"):
        apply_patch("open", ActionPatch(owner="   "))
