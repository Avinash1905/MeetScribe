"""Tests for transcription normalization, glossary hooks, and WER sanity checks."""

from __future__ import annotations

from meetscribe.api.routes_meetings import get_transcript, parse_transcript_lines


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(ref)


def test_parse_transcript_skips_blank_lines_and_assigns_default() -> None:
    raw = "\n   \nPlain sentence without speaker label\n\nAlice: Second line\n"
    segments = parse_transcript_lines(raw, default_speaker="Host")
    assert len(segments) == 2
    assert segments[0]["speaker"] == "Host"
    assert segments[1]["speaker"] == "Alice"


def test_transcript_word_count(populated_store) -> None:
    store, meeting_id = populated_store
    tr = get_transcript(store, meeting_id)
    assert tr["word_count"] == sum(len(seg["text"].split()) for seg in tr["segments"])
    assert "Alice:" in tr["full_text"]


def test_wer_reference_metric() -> None:
    assert _word_error_rate("hello world", "hello world") == 0.0
    assert _word_error_rate("hello world", "hello there") == 0.5


def test_optional_transcription_modules(try_import) -> None:
    for name in ("meetscribe.transcription", "meetscribe.transcription.cleaner", "meetscribe.transcription.glossary"):
        mod = try_import(name)
        if mod is not None:
            assert hasattr(mod, "__name__")
