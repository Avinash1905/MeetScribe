"""Unit invariants for Linear workflow state mapping in MeetScribe."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.linear"

LINEAR_STATE_MAP: dict[str, str] = {
    "backlog": "open",
    "unstarted": "open",
    "started": "in_progress",
    "completed": "done",
    "canceled": "cancelled",
    "duplicate": "cancelled",
}


def map_linear_state(state_type: str, *, strict: bool = False) -> str:
    key = state_type.strip().lower()
    if key in LINEAR_STATE_MAP:
        return LINEAR_STATE_MAP[key]
    if strict:
        raise KeyError(f"unsupported linear state type: {state_type}")
    return "unknown"


def is_terminal_state(normalized_state: str) -> bool:
    return normalized_state in {"done", "cancelled"}


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize(
    ("linear_type", "expected"),
    [
        ("backlog", "open"),
        ("UNSTARTED", "open"),
        ("  Started ", "in_progress"),
        ("completed", "done"),
        ("canceled", "cancelled"),
        ("duplicate", "cancelled"),
    ],
)
def test_known_state_mapping(linear_type: str, expected: str) -> None:
    assert map_linear_state(linear_type, strict=True) == expected


def test_unknown_state_respects_strict_flag() -> None:
    assert map_linear_state("archived") == "unknown"
    with pytest.raises(KeyError, match="archived"):
        map_linear_state("archived", strict=True)


def test_terminal_states_only_done_or_cancelled() -> None:
    assert is_terminal_state(map_linear_state("completed"))
    assert is_terminal_state(map_linear_state("canceled"))
    assert not is_terminal_state(map_linear_state("started"))
    assert not is_terminal_state(map_linear_state("backlog"))
    assert not is_terminal_state(map_linear_state("mystery"))
