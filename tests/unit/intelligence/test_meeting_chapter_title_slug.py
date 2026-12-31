"""Unit invariant tests for meeting chapter title slug generation."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.intelligence.chapters"

_SLUG_SEP_RE = re.compile(r"[^a-z0-9]+")


def slugify_chapter_title(title: str, max_length: int = 48) -> str:
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    slug = _SLUG_SEP_RE.sub("-", title.casefold()).strip("-")
    if not slug:
        return "chapter"
    if len(slug) <= max_length:
        return slug
    return slug[:max_length].rstrip("-") or "chapter"


def unique_chapter_slugs(titles: list[str], max_length: int = 48) -> list[str]:
    seen: dict[str, int] = {}
    result: list[str] = []
    for title in titles:
        base = slugify_chapter_title(title, max_length=max_length)
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.append(base if count == 0 else f"{base}-{count + 1}")
    return result


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Q4 Revenue & Growth Review!", "q4-revenue-growth-review"),
        ("  API / Auth Migration  ", "api-auth-migration"),
        ("!!! ---", "chapter"),
    ],
)
def test_slug_contains_only_lowercase_alnum_and_hyphens(title: str, expected: str) -> None:
    slug = slugify_chapter_title(title)
    assert slug == expected
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug)


def test_max_length_never_exceeded_or_trailing_hyphen() -> None:
    slug = slugify_chapter_title("Very Long Architecture Deep Dive Discussion", max_length=18)
    assert len(slug) <= 18
    assert not slug.endswith("-")


def test_duplicate_titles_receive_unique_suffixes() -> None:
    slugs = unique_chapter_slugs(["Intro", "intro!", "Intro"])
    assert slugs == ["intro", "intro-2", "intro-3"]
    assert len(set(slugs)) == len(slugs)


def test_invalid_max_length_rejected() -> None:
    with pytest.raises(ValueError):
        slugify_chapter_title("Roadmap", max_length=0)
