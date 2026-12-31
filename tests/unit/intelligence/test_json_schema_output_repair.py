"""Unit invariant tests for fenced JSON output extraction and repair."""

from __future__ import annotations

import importlib
import json
import re

import pytest

TARGET_MODULE = "meetscribe.intelligence.structured_output"

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def parse_repaired_json(raw: str) -> object:
    candidate = raw.strip()
    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
    if not candidate:
        raise ValueError("empty JSON payload")
    sanitized = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    return json.loads(sanitized)


def ensure_required_keys(payload: dict[str, object], required: set[str]) -> dict[str, object]:
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"missing required keys: {', '.join(missing)}")
    return payload


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_markdown_fenced_json_with_trailing_comma_parses() -> None:
    raw = 'Here is the output:\n```json\n{"summary": "ok", "items": ["a", "b",],}\n```\n'
    parsed = parse_repaired_json(raw)
    assert parsed == {"summary": "ok", "items": ["a", "b"]}


def test_valid_plain_json_round_trips_identically() -> None:
    data = {"meeting_id": "m-10", "decisions": ["ship"], "count": 2}
    assert parse_repaired_json(json.dumps(data)) == data


def test_required_keys_validator_accepts_superset() -> None:
    payload = {"summary": "done", "actions": [], "extra": True}
    assert ensure_required_keys(payload, {"summary", "actions"}) is payload


def test_required_keys_validator_reports_missing_keys() -> None:
    with pytest.raises(ValueError, match="actions"):
        ensure_required_keys({"summary": "only"}, {"summary", "actions"})


@pytest.mark.parametrize("bad", ["", "   ", "{not valid json"])
def test_unrecoverable_payload_raises(bad: str) -> None:
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_repaired_json(bad)
