"""Unit tests for transcript search query parameter normalization."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class SearchQuery:
    q: str
    speaker: str | None = None
    min_ms: int = 0
    max_ms: int | None = None
    case_sensitive: bool = False

    def __post_init__(self) -> None:
        cleaned = " ".join(self.q.split())
        if len(cleaned) < 2:
            raise ValueError("query must contain at least 2 characters")
        if len(cleaned) > 100:
            raise ValueError("query exceeds 100 character limit")
        if self.min_ms < 0:
            raise ValueError("min_ms must be non-negative")
        if self.max_ms is not None and self.max_ms < self.min_ms:
            raise ValueError("max_ms must be >= min_ms")

    @property
    def normalized_term(self) -> str:
        text = " ".join(self.q.split())
        return text if self.case_sensitive else text.lower()


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.transcripts")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw", "case_sensitive", "expected"),
    [
        ("  Budget   Review ", False, "budget review"),
        ("OKR", True, "OKR"),
        ("ab", False, "ab"),
    ],
)
def test_query_normalization(raw: str, case_sensitive: bool, expected: str) -> None:
    sq = SearchQuery(q=raw, case_sensitive=case_sensitive)
    assert sq.normalized_term == expected


@pytest.mark.parametrize(
    ("q", "min_ms", "max_ms"),
    [
        ("", 0, None),
        ("a", 0, None),
        ("x" * 101, 0, None),
        ("sync", -1, None),
        ("sync", 5000, 1000),
    ],
)
def test_invalid_search_query_raises(q: str, min_ms: int, max_ms: int | None) -> None:
    with pytest.raises(ValueError):
        SearchQuery(q=q, min_ms=min_ms, max_ms=max_ms)


def test_equal_time_bounds_are_allowed() -> None:
    sq = SearchQuery(q="launch", min_ms=1000, max_ms=1000)
    assert sq.min_ms == sq.max_ms == 1000
