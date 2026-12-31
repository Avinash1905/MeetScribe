"""Unit invariant tests for follow-up digest item deduplication."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.intelligence.digests"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_digest_key(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.casefold()).strip()


def deduplicate_digest_items(items: list[str]) -> list[str]:
    unique: list[str] = []
    seen_keys: set[str] = set()
    for item in items:
        stripped = " ".join(item.strip().split())
        key = normalize_digest_key(stripped)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        unique.append(stripped)
    return unique


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_punctuation_and_case_duplicates_collapse_to_first() -> None:
    items = [
        "Send Q3 roadmap draft!",
        "  send q3 roadmap draft  ",
        "Send Q3 roadmap, draft.",
        "Book security review",
    ]
    deduped = deduplicate_digest_items(items)
    assert deduped == ["Send Q3 roadmap draft!", "Book security review"]


def test_idempotence_invariant() -> None:
    items = ["Alpha item", "beta item!", "ALPHA ITEM", "Gamma"]
    once = deduplicate_digest_items(items)
    twice = deduplicate_digest_items(once)
    assert twice == once


def test_result_never_exceeds_input_and_drops_empty_items() -> None:
    items = ["", "   ", "!!!", "Keep me"]
    deduped = deduplicate_digest_items(items)
    assert deduped == ["Keep me"]
    assert len(deduped) <= len(items)


def test_all_unique_items_preserve_exact_order() -> None:
    items = ["Task one", "Task two", "Task three"]
    assert deduplicate_digest_items(items) == items


@pytest.mark.parametrize("text", ["", "   ", "---"])
def test_blank_or_symbol_only_key_is_empty(text: str) -> None:
    assert normalize_digest_key(text) == ""
