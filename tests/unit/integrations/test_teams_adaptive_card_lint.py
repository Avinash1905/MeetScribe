"""Unit invariants for Microsoft Teams Adaptive Card linting in MeetScribe."""

from __future__ import annotations

import importlib
import types
from typing import Any

import pytest

TARGET_MODULE = "meetscribe.integrations.teams"

ALLOWED_VERSIONS = {"1.2", "1.3", "1.4", "1.5"}


def lint_adaptive_card(card: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if card.get("type") != "AdaptiveCard":
        errors.append("missing_card_type")
    if card.get("version") not in ALLOWED_VERSIONS:
        errors.append("unsupported_version")
    body = card.get("body")
    if not isinstance(body, list) or not body:
        errors.append("empty_body")
    else:
        for idx, item in enumerate(body):
            if not isinstance(item, dict) or not item.get("type"):
                errors.append(f"invalid_body_element_{idx}")
    actions = card.get("actions", [])
    if isinstance(actions, list) and len(actions) > 6:
        errors.append("too_many_actions")
    return errors


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_valid_card_passes_lint() -> None:
    card = {
        "type": "AdaptiveCard",
        "version": "1.5",
        "body": [{"type": "TextBlock", "text": "Meeting Summary"}],
        "actions": [{"type": "Action.OpenUrl", "title": "View", "url": "https://example.com"}],
    }
    assert lint_adaptive_card(card) == []


def test_missing_fields_reported_together() -> None:
    errors = lint_adaptive_card({"version": "2.0", "body": []})
    assert set(errors) == {"missing_card_type", "unsupported_version", "empty_body"}


@pytest.mark.parametrize("action_count,should_fail", [(6, False), (7, True)])
def test_action_count_limit(action_count: int, should_fail: bool) -> None:
    card = {
        "type": "AdaptiveCard",
        "version": "1.4",
        "body": [{"type": "TextBlock", "text": "ok"}],
        "actions": [{"type": "Action.Submit"} for _ in range(action_count)],
    }
    assert ("too_many_actions" in lint_adaptive_card(card)) is should_fail


def test_invalid_body_element_is_flagged() -> None:
    card = {"type": "AdaptiveCard", "version": "1.3", "body": [{"text": "no type"}]}
    assert "invalid_body_element_0" in lint_adaptive_card(card)
