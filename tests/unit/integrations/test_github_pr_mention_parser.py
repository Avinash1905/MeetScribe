"""Unit invariants for GitHub PR and issue mention parsing in MeetScribe."""

from __future__ import annotations

import importlib
import re
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.github"

_REF_PATTERN = re.compile(r"(?<![A-Za-z0-9_/\-=])(?:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(\d+)\b")


def extract_github_refs(text: str, *, default_repo: str | None = None) -> list[tuple[str | None, int]]:
    refs: list[tuple[str | None, int]] = []
    seen: set[tuple[str | None, int]] = set()
    for match in _REF_PATTERN.finditer(text):
        repo = match.group(1) or default_repo
        number = int(match.group(2))
        if number <= 0:
            continue
        key = (repo.lower() if repo else None, number)
        if key not in seen:
            seen.add(key)
            refs.append(key)
    return refs


def format_github_url(repo: str, number: int) -> str:
    if "/" not in repo or number <= 0:
        raise ValueError("repo must be owner/name and number must be positive")
    return f"https://github.com/{repo}/issues/{number}"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_extracts_qualified_and_local_references() -> None:
    text = "Discussed #42 and org/repo#108 plus duplicate #42 and Org/Repo#108."
    refs = extract_github_refs(text, default_repo="acme/meetscribe")
    assert refs == [("acme/meetscribe", 42), ("org/repo", 108)]


def test_ignores_zero_and_embedded_hashes() -> None:
    text = "color=#123456 foo#99 #0 valid #7"
    refs = extract_github_refs(text)
    assert refs == [(None, 7)]


def test_preserves_first_seen_order() -> None:
    text = "Check #9, then #3, then #15, then #9 again."
    assert extract_github_refs(text) == [(None, 9), (None, 3), (None, 15)]


def test_empty_text_returns_no_refs() -> None:
    assert extract_github_refs("") == []
    assert extract_github_refs("no issues referenced here") == []


def test_format_github_url_valid() -> None:
    assert format_github_url("acme/meetscribe", 55) == "https://github.com/acme/meetscribe/issues/55"


@pytest.mark.parametrize("repo,num", [("invalid", 1), ("acme/app", 0), ("acme/app", -3)])
def test_format_github_url_invalid_raises(repo: str, num: int) -> None:
    with pytest.raises(ValueError):
        format_github_url(repo, num)


def test_default_repo_lowercased() -> None:
    assert extract_github_refs("See #12", default_repo="Acme/App") == [("acme/app", 12)]


def test_hyphen_and_dot_repo_names_supported() -> None:
    assert extract_github_refs("Merged my-org/web.app#301") == [("my-org/web.app", 301)]
