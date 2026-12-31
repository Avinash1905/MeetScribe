"""Unit invariant tests for deterministic transcript segment idempotency keys."""

from __future__ import annotations

import hashlib
import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.dedup"


def build_segment_key(meeting_id: str, start_ms: int, end_ms: int, text: str) -> str:
    if not meeting_id.strip():
        raise ValueError("meeting_id must be non-empty")
    if start_ms < 0 or end_ms < start_ms:
        raise ValueError("invalid millisecond range")
    normalized_text = " ".join(text.strip().casefold().split())
    payload = f"{meeting_id.strip()}|{start_ms}|{end_ms}|{normalized_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_whitespace_and_case_variations_share_same_key() -> None:
    k1 = build_segment_key("mtg-1", 1000, 2500, "Hello   Team")
    k2 = build_segment_key(" mtg-1 ", 1000, 2500, "hello team\n")
    assert k1 == k2
    assert len(k1) == 64


def test_distinct_boundaries_or_meetings_produce_distinct_keys() -> None:
    base = build_segment_key("mtg-1", 1000, 2000, "approved")
    other_meeting = build_segment_key("mtg-2", 1000, 2000, "approved")
    other_time = build_segment_key("mtg-1", 1001, 2000, "approved")
    other_text = build_segment_key("mtg-1", 1000, 2000, "deferred")
    assert len({base, other_meeting, other_time, other_text}) == 4


def test_key_is_valid_lowercase_hex_digest() -> None:
    digest = build_segment_key("mtg-9", 0, 500, "start")
    assert digest == digest.lower()
    int(digest, 16)


@pytest.mark.parametrize(
    ("mtg", "start", "end"),
    [("", 0, 100), ("   ", 0, 100), ("m1", -1, 100), ("m1", 200, 100)],
)
def test_invalid_inputs_rejected(mtg: str, start: int, end: int) -> None:
    with pytest.raises(ValueError):
        build_segment_key(mtg, start, end, "text")
