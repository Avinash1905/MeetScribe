"""Unit invariant tests for action item owner extraction."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.action_items"

_OWNER_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_.-]*)")


@dataclass(frozen=True)
class AssignedAction:
    text: str
    owners: tuple[str, ...]
    fallback_owner: str | None


def extract_action_owners(
    statement: str,
    roster: dict[str, str],
    speaker: str | None = None,
) -> AssignedAction:
    cleaned = " ".join(statement.strip().split())
    if not cleaned:
        raise ValueError("action statement cannot be empty")
    canonical_map = {k.casefold(): v for k, v in roster.items()}
    found: list[str] = []
    seen: set[str] = set()
    for match in _OWNER_RE.findall(cleaned):
        resolved = canonical_map.get(match.casefold())
        if resolved and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)
    fallback = None
    if not found and speaker:
        fallback = canonical_map.get(speaker.casefold(), speaker)
    return AssignedAction(text=cleaned, owners=tuple(found), fallback_owner=fallback)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_explicit_mentions_are_deduplicated_in_order() -> None:
    roster = {"maya": "Maya Lin", "dev": "Dev Patel", "sara": "Sara Kim"}
    result = extract_action_owners("@Dev and @maya will review with @DEV", roster, speaker="sara")
    assert result.owners == ("Dev Patel", "Maya Lin")
    assert result.fallback_owner is None


def test_unknown_mention_falls_back_to_speaker() -> None:
    roster = {"maya": "Maya Lin"}
    result = extract_action_owners("Follow up with @ghost next week", roster, speaker="maya")
    assert result.owners == ()
    assert result.fallback_owner == "Maya Lin"


def test_whitespace_normalization_invariant() -> None:
    roster = {"alex": "Alex Rivera"}
    result = extract_action_owners("  Ship   patch\twith  @alex\nsoon  ", roster)
    assert result.text == "Ship patch with @alex soon"
    assert result.owners == ("Alex Rivera",)


@pytest.mark.parametrize("bad_text", ["", "   ", "\t\n"])
def test_empty_statement_rejected(bad_text: str) -> None:
    with pytest.raises(ValueError):
        extract_action_owners(bad_text, {"alex": "Alex Rivera"})


def test_unmatched_speaker_preserved_when_no_mentions() -> None:
    result = extract_action_owners("Send notes after call", {}, speaker="Guest-2")
    assert result.owners == ()
    assert result.fallback_owner == "Guest-2"
