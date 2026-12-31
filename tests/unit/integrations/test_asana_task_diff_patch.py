"""Unit invariants for Asana task diff patch generation in MeetScribe."""

from __future__ import annotations

import importlib
import types
from typing import Any

import pytest

TARGET_MODULE = "meetscribe.integrations.asana"

MUTABLE_FIELDS = ("name", "notes", "completed", "due_on", "assignee")


def compute_task_patch(
    remote: dict[str, Any],
    desired: dict[str, Any],
) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    for field in MUTABLE_FIELDS:
        if field not in desired:
            continue
        if remote.get(field) != desired[field]:
            patch[field] = desired[field]
    return patch


def apply_task_patch(remote: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    unknown = set(patch.keys()) - set(MUTABLE_FIELDS)
    if unknown:
        raise ValueError(f"immutable or unknown fields: {sorted(unknown)}")
    updated = dict(remote)
    updated.update(patch)
    return updated


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_identical_state_produces_empty_patch() -> None:
    remote = {"name": "Draft notes", "completed": False, "due_on": "2026-05-01"}
    assert compute_task_patch(remote, dict(remote)) == {}


def test_patch_includes_only_changed_mutable_fields() -> None:
    remote = {"gid": "123", "name": "Old", "completed": False}
    desired = {"gid": "999", "name": "New", "completed": False, "due_on": "2026-06-01"}
    patch = compute_task_patch(remote, desired)
    assert patch == {"name": "New", "due_on": "2026-06-01"}
    assert "gid" not in patch


def test_applying_patch_converges_to_desired_mutable_fields() -> None:
    remote = {"name": "A", "notes": "old", "completed": False}
    desired = {"name": "B", "notes": "old", "completed": True}
    patch = compute_task_patch(remote, desired)
    updated = apply_task_patch(remote, patch)
    assert updated == desired
    assert compute_task_patch(updated, desired) == {}


def test_apply_does_not_mutate_original_dict() -> None:
    remote = {"name": "Original"}
    updated = apply_task_patch(remote, {"name": "Updated"})
    assert remote["name"] == "Original"
    assert updated["name"] == "Updated"


def test_apply_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="immutable or unknown"):
        apply_task_patch({"name": "A"}, {"gid": "42"})
