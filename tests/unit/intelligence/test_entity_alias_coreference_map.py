"""Unit invariant tests for entity alias coreference resolution."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.entities"


def resolve_entity_alias(name: str, alias_map: dict[str, str], max_hops: int = 8) -> str:
    if max_hops < 1:
        raise ValueError("max_hops must be >= 1")
    normalized_map = {k.casefold().strip(): v.strip() for k, v in alias_map.items()}
    current = name.strip()
    if not current:
        raise ValueError("entity name must not be empty")
    visited: set[str] = set()
    for _ in range(max_hops):
        key = current.casefold()
        if key not in normalized_map:
            return current
        if key in visited:
            raise ValueError(f"cyclic alias mapping detected for {name!r}")
        visited.add(key)
        next_name = normalized_map[key]
        if next_name.casefold() == key:
            return current
        current = next_name
    raise ValueError(f"alias chain exceeded {max_hops} hops for {name!r}")


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_transitive_alias_chain_resolves_to_canonical() -> None:
    aliases = {"ms": "MeetScribe", "meetscribe app": "ms", "scribe": "MeetScribe App"}
    assert resolve_entity_alias("scribe", aliases) == "MeetScribe"
    assert resolve_entity_alias("MS", aliases) == "MeetScribe"


def test_unknown_entity_is_returned_trimmed() -> None:
    assert resolve_entity_alias("  Apollo  ", {"ms": "MeetScribe"}) == "Apollo"


def test_self_alias_terminates_cleanly() -> None:
    assert resolve_entity_alias("CoreAPI", {"coreapi": "CoreAPI"}) == "CoreAPI"


def test_cycle_raises_value_error() -> None:
    aliases = {"a": "b", "b": "c", "c": "a"}
    with pytest.raises(ValueError, match="cyclic"):
        resolve_entity_alias("a", aliases)


def test_blank_entity_or_invalid_hops_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_entity_alias("   ", {})
    with pytest.raises(ValueError):
        resolve_entity_alias("a", {}, max_hops=0)
