"""Turn-aware sliding-window transcript chunker."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Sequence

from meetscribe.memory.base import TranscriptChunk, TranscriptTurn, estimate_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Configuration options for turn-aware transcript chunking."""

    max_tokens: int = 240
    min_tokens: int = 24
    overlap_turns: int = 1
    max_silence_gap_ms: int = 15_000
    merge_consecutive_same_speaker: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.min_tokens < 0:
            raise ValueError("min_tokens cannot be negative")
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens cannot exceed max_tokens")
        if self.overlap_turns < 0:
            raise ValueError("overlap_turns cannot be negative")
        if self.max_silence_gap_ms < 0:
            raise ValueError("max_silence_gap_ms cannot be negative")


def _stable_chunk_id(meeting_id: str, chunk_index: int, turn_ids: Sequence[str]) -> str:
    digest = hashlib.sha1(
        f"{meeting_id}:{chunk_index}:{','.join(turn_ids)}".encode("utf-8")
    ).hexdigest()[:12]
    return f"chk_{meeting_id}_{chunk_index:04d}_{digest}"


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    """Split a long utterance on sentence boundaries, falling back to words."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return []
    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = estimate_tokens(sentence)
        if sent_tokens > max_tokens:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_tokens = 0
            words = sentence.split()
            word_budget = max(1, int(max_tokens / 1.3))
            for idx in range(0, len(words), word_budget):
                pieces.append(" ".join(words[idx : idx + word_budget]))
            continue
        if current and current_tokens + sent_tokens > max_tokens:
            pieces.append(" ".join(current))
            current = [sentence]
            current_tokens = sent_tokens
        else:
            current.append(sentence)
            current_tokens += sent_tokens

    if current:
        pieces.append(" ".join(current))
    return pieces


class TurnAwareChunker:
    """Segments ordered meeting turns into overlapping searchable chunks."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk(self, turns: Sequence[TranscriptTurn]) -> list[TranscriptChunk]:
        """Split transcript turns into chunks preserving speaker and timing context."""
        if not turns:
            return []

        ordered = sorted(turns, key=lambda t: (t.meeting_id, t.start_ms, t.end_ms))
        grouped_by_meeting: dict[str, list[TranscriptTurn]] = {}
        for turn in ordered:
            if not turn.text.strip():
                continue
            grouped_by_meeting.setdefault(turn.meeting_id, []).append(turn)

        chunks: list[TranscriptChunk] = []
        for meeting_id, meeting_turns in grouped_by_meeting.items():
            normalized = self._normalize_turns(meeting_turns)
            chunks.extend(self._chunk_meeting(meeting_id, normalized))
        return chunks

    def _normalize_turns(self, turns: Sequence[TranscriptTurn]) -> list[TranscriptTurn]:
        """Merge adjacent same-speaker turns if short, and split oversized turns."""
        merged: list[TranscriptTurn] = []
        for turn in turns:
            if (
                self.config.merge_consecutive_same_speaker
                and merged
                and merged[-1].speaker == turn.speaker
                and (turn.start_ms - merged[-1].end_ms) <= self.config.max_silence_gap_ms
            ):
                prev = merged[-1]
                combined_text = f"{prev.text.strip()} {turn.text.strip()}"
                if estimate_tokens(combined_text) <= self.config.max_tokens:
                    merged[-1] = TranscriptTurn(
                        turn_id=prev.turn_id,
                        meeting_id=prev.meeting_id,
                        speaker=prev.speaker,
                        text=combined_text,
                        start_ms=prev.start_ms,
                        end_ms=max(prev.end_ms, turn.end_ms),
                        metadata={**prev.metadata, **turn.metadata},
                    )
                    continue
            merged.append(turn)

        expanded: list[TranscriptTurn] = []
        for turn in merged:
            if estimate_tokens(turn.text) <= self.config.max_tokens:
                expanded.append(turn)
                continue
            segments = _split_oversized_text(turn.text, self.config.max_tokens)
            span_ms = max(1, turn.duration_ms)
            seg_count = len(segments)
            for seg_idx, segment in enumerate(segments):
                seg_start = turn.start_ms + (span_ms * seg_idx) // seg_count
                seg_end = (
                    turn.end_ms
                    if seg_idx == seg_count - 1
                    else turn.start_ms + (span_ms * (seg_idx + 1)) // seg_count
                )
                expanded.append(
                    TranscriptTurn(
                        turn_id=f"{turn.turn_id}#p{seg_idx}",
                        meeting_id=turn.meeting_id,
                        speaker=turn.speaker,
                        text=segment,
                        start_ms=seg_start,
                        end_ms=max(seg_start, seg_end),
                        metadata={**turn.metadata, "split_part": seg_idx},
                    )
                )
        return expanded

    def _chunk_meeting(
        self, meeting_id: str, turns: Sequence[TranscriptTurn]
    ) -> list[TranscriptChunk]:
        chunks: list[TranscriptChunk] = []
        window: list[TranscriptTurn] = []
        window_tokens = 0

        for turn in turns:
            turn_tokens = estimate_tokens(turn.format_line())
            gap_exceeded = bool(
                window
                and (turn.start_ms - window[-1].end_ms) > self.config.max_silence_gap_ms
            )
            budget_exceeded = bool(
                window and (window_tokens + turn_tokens) > self.config.max_tokens
            )

            if window and (budget_exceeded or gap_exceeded):
                chunks.append(self._build_chunk(meeting_id, len(chunks), window))
                if gap_exceeded or self.config.overlap_turns == 0:
                    window = []
                else:
                    overlap_slice = window[-self.config.overlap_turns :]
                    window = list(overlap_slice)
                window_tokens = sum(estimate_tokens(t.format_line()) for t in window)
                while window and window_tokens + turn_tokens > self.config.max_tokens:
                    dropped = window.pop(0)
                    window_tokens -= estimate_tokens(dropped.format_line())

            window.append(turn)
            window_tokens += turn_tokens

        if window:
            final_chunk = self._build_chunk(meeting_id, len(chunks), window)
            if (
                chunks
                and final_chunk.token_count < self.config.min_tokens
                and chunks[-1].token_count + final_chunk.token_count
                <= int(self.config.max_tokens * 1.25)
            ):
                prev = chunks.pop()
                combined_turn_ids = tuple(
                    dict.fromkeys((*prev.turn_ids, *final_chunk.turn_ids))
                )
                combined_speakers = tuple(
                    dict.fromkeys((*prev.speakers, *final_chunk.speakers))
                )
                combined_text = f"{prev.text}\n{final_chunk.text}"
                chunks.append(
                    TranscriptChunk(
                        chunk_id=_stable_chunk_id(
                            meeting_id, len(chunks), combined_turn_ids
                        ),
                        meeting_id=meeting_id,
                        text=combined_text,
                        start_ms=prev.start_ms,
                        end_ms=final_chunk.end_ms,
                        speakers=combined_speakers,
                        turn_ids=combined_turn_ids,
                        token_count=estimate_tokens(combined_text),
                        chunk_index=len(chunks),
                        metadata={"merged_tail": True},
                    )
                )
            else:
                chunks.append(final_chunk)

        return chunks

    @staticmethod
    def _build_chunk(
        meeting_id: str, chunk_index: int, turns: Sequence[TranscriptTurn]
    ) -> TranscriptChunk:
        lines = [t.format_line() for t in turns]
        text = "\n".join(lines)
        turn_ids = tuple(t.turn_id for t in turns)
        speakers = tuple(dict.fromkeys(t.speaker for t in turns))
        return TranscriptChunk(
            chunk_id=_stable_chunk_id(meeting_id, chunk_index, turn_ids),
            meeting_id=meeting_id,
            text=text,
            start_ms=turns[0].start_ms,
            end_ms=turns[-1].end_ms,
            speakers=speakers,
            turn_ids=turn_ids,
            token_count=estimate_tokens(text),
            chunk_index=chunk_index,
            metadata={"turn_count": len(turns)},
        )
