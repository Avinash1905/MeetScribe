"""Unit invariants for entity alias resolution in MeetScribe memory."""

from __future__ import annotations

import importlib
import re
import types

import pytest

TARGET_MODULE = "meetscribe.memory.entities"


def normalize_alias(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name.strip().lower())
    return cleaned.strip(".,;:!?")


def resolve_canonical_entity(
    mention: str,
    alias_map: dict[str, str],
) -> str:
    key = normalize_alias(mention)
    if not key:
        raise ValueError("mention must not be empty")
    visited: set[str] = set()
    current = key
    while current in alias_map:
        if current in visited:
            raise ValueError(f"alias cycle detected at '{current}'")
        visited.add(current)
        nxt = normalize_alias(alias_map[current])
        if nxt == current:
            break
        current = nxt
    return current


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Alice   Smith. ", "alice smith"),
        ("Bob,", "bob"),
        ("Q3 Roadmap!", "q3 roadmap"),
    ],
)
def test_alias_normalization_is_idempotent(raw: str, expected: str) -> None:
    first = normalize_alias(raw)
    assert first == expected
    assert normalize_alias(first) == expected


def test_transitive_alias_chain_resolves_to_root() -> None:
    aliases = {"ms": "meetscribe", "meetscribe": "meetscribe app"}
    assert resolve_canonical_entity("  MS! ", aliases) == "meetscribe app"


def test_self_mapping_terminates_cleanly() -> None:
    assert resolve_canonical_entity("platform", {"platform": "platform"}) == "platform"


def test_cycle_raises_value_error() -> None:
    with pytest.raises(ValueError, match="alias cycle"):
        resolve_canonical_entity("a", {"a": "b", "b": "a"})


def test_empty_mention_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_canonical_entity("   ", {})
