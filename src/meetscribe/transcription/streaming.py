"""Live streaming segment buffer with local-agreement stabilization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class PartialSegment:
    """Mutable interim ASR hypothesis emitted during live audio streaming."""

    stream_id: str
    speaker: str
    text: str
    start: float
    end: float
    confidence: float = 0.8
    received_at: float = 0.0
    is_final: bool = False


@dataclass(frozen=True)
class FinalizedSegment:
    """Committed transcript segment safe for downstream UI and intelligence pipelines."""

    sequence: int
    stream_id: str
    speaker: str
    text: str
    start: float
    end: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class BufferConfig:
    """Tuning parameters for streaming hypothesis stabilization and flushing."""

    agreement_window: int = 2
    max_latency_seconds: float = 8.0
    stale_timeout_seconds: float = 4.0
    coalesce_gap_seconds: float = 1.2
    max_history: int = 500
    min_commit_words: int = 2

    def __post_init__(self) -> None:
        if self.agreement_window < 2:
            raise ValueError("agreement_window must be >= 2.")
        if self.max_latency_seconds <= 0 or self.stale_timeout_seconds <= 0:
            raise ValueError("Timeout and latency limits must be positive.")


@dataclass
class _TrackState:
    stream_id: str
    speaker: str
    start: float
    end: float
    first_seen_at: float
    last_seen_at: float
    committed_words: int = 0
    latest_text: str = ""
    latest_confidence: float = 0.0
    history: deque[list[str]] = field(default_factory=deque)


def _common_prefix_len(sequences: list[list[str]]) -> int:
    if not sequences:
        return 0
    shortest = min(len(seq) for seq in sequences)
    count = 0
    for idx in range(shortest):
        token = sequences[0][idx].casefold()
        if all(seq[idx].casefold() == token for seq in sequences[1:]):
            count += 1
        else:
            break
    return count


class StreamingSegmentBuffer:
    """Stabilize noisy live ASR partials and emit ordered finalized segments."""

    def __init__(
        self,
        config: BufferConfig | None = None,
        *,
        on_commit: Callable[[FinalizedSegment], None] | None = None,
    ) -> None:
        self.config = config or BufferConfig()
        self._on_commit = on_commit
        self._tracks: dict[str, _TrackState] = {}
        self._committed: deque[FinalizedSegment] = deque(maxlen=self.config.max_history)
        self._seq = 0

    @property
    def active_count(self) -> int:
        """Number of open stream tracks awaiting finalization."""
        return len(self._tracks)

    @property
    def committed_segments(self) -> list[FinalizedSegment]:
        """Snapshot of recently committed finalized segments."""
        return list(self._committed)

    def _emit(
        self,
        state: _TrackState,
        text: str,
        start: float,
        end: float,
        reason: str,
    ) -> FinalizedSegment | None:
        cleaned = text.strip()
        if not cleaned:
            return None

        if self._committed:
            last = self._committed[-1]
            if (
                last.stream_id == state.stream_id
                and last.speaker == state.speaker
                and reason == "local_agreement"
                and start - last.end <= self.config.coalesce_gap_seconds
            ):
                merged = FinalizedSegment(
                    sequence=last.sequence,
                    stream_id=last.stream_id,
                    speaker=last.speaker,
                    text=f"{last.text} {cleaned}".strip(),
                    start=last.start,
                    end=max(last.end, end),
                    confidence=round((last.confidence + state.latest_confidence) * 0.5, 4),
                    reason="coalesced_agreement",
                )
                self._committed[-1] = merged
                if self._on_commit:
                    self._on_commit(merged)
                return merged

        self._seq += 1
        segment = FinalizedSegment(
            sequence=self._seq,
            stream_id=state.stream_id,
            speaker=state.speaker,
            text=cleaned,
            start=round(start, 3),
            end=round(max(start, end), 3),
            confidence=round(state.latest_confidence, 4),
            reason=reason,
        )
        self._committed.append(segment)
        if self._on_commit:
            self._on_commit(segment)
        return segment

    def push(self, partial: PartialSegment) -> list[FinalizedSegment]:
        """Ingest an interim or final ASR event and return any newly finalized segments."""
        now = partial.received_at
        emitted: list[FinalizedSegment] = []
        state = self._tracks.get(partial.stream_id)
        if state is None:
            state = _TrackState(
                stream_id=partial.stream_id,
                speaker=partial.speaker,
                start=partial.start,
                end=partial.end,
                first_seen_at=now,
                last_seen_at=now,
                history=deque(maxlen=self.config.agreement_window),
            )
            self._tracks[partial.stream_id] = state

        tokens = partial.text.split()
        state.speaker = partial.speaker
        state.end = max(state.end, partial.end)
        state.last_seen_at = now
        state.latest_text = partial.text.strip()
        state.latest_confidence = partial.confidence
        state.history.append(tokens)

        if partial.is_final:
            remaining = tokens[state.committed_words :]
            seg = self._emit(state, " ".join(remaining), state.start, state.end, "explicit_final")
            if seg:
                emitted.append(seg)
            self._tracks.pop(partial.stream_id, None)
        elif len(state.history) >= self.config.agreement_window:
            prefix_len = _common_prefix_len(list(state.history))
            newly_stable = prefix_len - state.committed_words
            if newly_stable >= self.config.min_commit_words:
                slice_tokens = tokens[state.committed_words : prefix_len]
                seg = self._emit(
                    state,
                    " ".join(slice_tokens),
                    state.start,
                    state.end,
                    "local_agreement",
                )
                if seg:
                    emitted.append(seg)
                state.committed_words = prefix_len
                state.start = partial.end
        elif now - state.first_seen_at >= self.config.max_latency_seconds:
            remaining = tokens[state.committed_words :]
            seg = self._emit(state, " ".join(remaining), state.start, state.end, "max_latency")
            if seg:
                emitted.append(seg)
            self._tracks.pop(partial.stream_id, None)

        emitted.extend(self.expire_stale(now))
        return emitted

    def expire_stale(self, current_time: float) -> list[FinalizedSegment]:
        """Force-commit tracks that have not received updates within the timeout window."""
        emitted: list[FinalizedSegment] = []
        stale_ids = [
            stream_id
            for stream_id, state in self._tracks.items()
            if current_time - state.last_seen_at >= self.config.stale_timeout_seconds
        ]
        for stream_id in stale_ids:
            state = self._tracks.pop(stream_id)
            tokens = state.latest_text.split()
            remaining = tokens[state.committed_words :]
            seg = self._emit(state, " ".join(remaining), state.start, state.end, "stale_timeout")
            if seg:
                emitted.append(seg)
        return emitted

    def flush(self) -> list[FinalizedSegment]:
        """Commit all active tracks and reset the live buffer."""
        emitted: list[FinalizedSegment] = []
        for stream_id in list(self._tracks.keys()):
            state = self._tracks.pop(stream_id)
            tokens = state.latest_text.split()
            remaining = tokens[state.committed_words :]
            seg = self._emit(state, " ".join(remaining), state.start, state.end, "flush")
            if seg:
                emitted.append(seg)
        return emitted

    def preview_active(self) -> list[str]:
        """Return uncommitted preview text for each open stream track."""
        previews: list[str] = []
        for state in self._tracks.values():
            tokens = state.latest_text.split()
            remainder = " ".join(tokens[state.committed_words :]).strip()
            if remainder:
                previews.append(f"{state.speaker}: {remainder}")
        return previews
