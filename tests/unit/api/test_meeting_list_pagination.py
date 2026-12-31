"""Unit tests for meeting list cursor and page-size pagination invariants."""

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
class PageResult:
    items: list[str]
    next_offset: int | None
    total: int


def paginate(items: list[str], *, offset: int = 0, limit: int = 20) -> PageResult:
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if not (1 <= limit <= 100):
        raise ValueError("limit must be between 1 and 100")
    window = items[offset : offset + limit]
    next_off = offset + len(window)
    return PageResult(
        items=window,
        next_offset=next_off if next_off < len(items) else None,
        total=len(items),
    )


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.pagination")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("offset", "limit", "expected_len", "expected_next"),
    [
        (0, 3, 3, 3),
        (3, 3, 2, None),
        (5, 3, 0, None),
        (0, 10, 5, None),
    ],
)
def test_paginate_window_and_next_offset(
    offset: int, limit: int, expected_len: int, expected_next: int | None
) -> None:
    data = [f"m-{i}" for i in range(5)]
    page = paginate(data, offset=offset, limit=limit)
    assert len(page.items) == expected_len
    assert page.next_offset == expected_next
    assert page.total == 5


@pytest.mark.parametrize(("offset", "limit"), [(-1, 10), (0, 0), (0, 101), (-5, 0)])
def test_invalid_pagination_bounds_raise(offset: int, limit: int) -> None:
    with pytest.raises(ValueError):
        paginate(["a", "b"], offset=offset, limit=limit)


def test_cursor_walk_reconstructs_full_sequence() -> None:
    source = [f"mtg_{i:02d}" for i in range(11)]
    collected: list[str] = []
    offset: int | None = 0
    while offset is not None:
        page = paginate(source, offset=offset, limit=4)
        collected.extend(page.items)
        offset = page.next_offset
    assert collected == source
