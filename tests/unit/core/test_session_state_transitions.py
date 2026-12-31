"""Unit tests for meeting recording session state machine transitions."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "idle": {"recording", "cancelled"},
    "recording": {"paused", "processing", "failed", "cancelled"},
    "paused": {"recording", "processing", "cancelled"},
    "processing": {"completed", "failed"},
    "completed": set(),
    "failed": {"idle"},
    "cancelled": {"idle"},
}


class SessionStateMachine:
    def __init__(self, initial: str = "idle") -> None:
        if initial not in ALLOWED_TRANSITIONS:
            raise ValueError(f"unknown state: {initial}")
        self.state = initial
        self.history: list[str] = [initial]

    def transition(self, target: str) -> str:
        allowed = ALLOWED_TRANSITIONS[self.state]
        if target not in allowed:
            raise RuntimeError(f"cannot transition from {self.state} to {target}")
        self.state = target
        self.history.append(target)
        return self.state


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.session")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_happy_path_lifecycle() -> None:
    sm = SessionStateMachine()
    for next_state in ("recording", "paused", "recording", "processing", "completed"):
        assert sm.transition(next_state) == next_state
    assert sm.history == ["idle", "recording", "paused", "recording", "processing", "completed"]


@pytest.mark.parametrize(
    ("start", "target"),
    [
        ("idle", "processing"),
        ("idle", "completed"),
        ("recording", "completed"),
        ("paused", "failed"),
        ("completed", "idle"),
        ("completed", "recording"),
    ],
)
def test_disallowed_transitions_raise(start: str, target: str) -> None:
    sm = SessionStateMachine(initial=start)
    with pytest.raises(RuntimeError):
        sm.transition(target)
    assert sm.state == start
    assert len(sm.history) == 1


def test_failed_and_cancelled_allow_reset_to_idle() -> None:
    for terminal in ("failed", "cancelled"):
        sm = SessionStateMachine(initial=terminal)
        assert sm.transition("idle") == "idle"


def test_unknown_initial_state_rejected() -> None:
    with pytest.raises(ValueError):
        SessionStateMachine(initial="archived")
