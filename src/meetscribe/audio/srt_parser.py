"""SubRip (`.srt`) subtitle parser, writer, and TranscriptLoader implementation."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from pathlib import Path

from meetscribe.core.exceptions import TranscriptParseError
from meetscribe.core.models import Meeting, MeetingSource, Speaker, TranscriptSegment
from meetscribe.core.utils import format_srt_timecode, parse_timecode, slugify

_CUE_ARROW = "-->"
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_SPEAKER_RE = re.compile(r"^\s*(?:\[([^\]]+)\]|([A-Za-z][A-Za-z0-9 .'\-]{0,40})):\s+(.+)$", re.DOTALL)


def _clean_srt_text(raw: str) -> str:
    return html.unescape(_TAG_RE.sub("", raw)).strip()


def _split_speaker(raw_text: str, default_speaker: str) -> tuple[str, str]:
    cleaned = _clean_srt_text(raw_text)
    match = _SPEAKER_RE.match(cleaned)
    if match:
        speaker = (match.group(1) or match.group(2) or default_speaker).strip()
        return speaker, match.group(3).strip()
    return default_speaker, cleaned


def parse_srt_text(
    content: str,
    *,
    default_speaker: str = "Speaker 1",
    strict_indices: bool = False,
) -> tuple[list[TranscriptSegment], list[Speaker]]:
    """Parse SubRip (SRT) content into transcript segments and speakers."""
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return [], []

    blocks = re.split(r"\n{2,}", normalized)
    segments: list[TranscriptSegment] = []
    speakers_by_id: dict[str, Speaker] = {}

    for expected_idx, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip() != ""]
        if not lines:
            continue

        cue_idx = str(expected_idx)
        timing_pos = 0
        if _CUE_ARROW not in lines[0]:
            if not lines[0].isdigit():
                raise TranscriptParseError(
                    f"Expected numeric SRT cue index, got {lines[0]!r}",
                    format_name="srt",
                    line_number=expected_idx,
                )
            cue_idx = lines[0]
            if strict_indices and int(cue_idx) != expected_idx:
                raise TranscriptParseError(
                    f"Expected SRT cue index {expected_idx}, got {cue_idx}",
                    format_name="srt",
                    line_number=expected_idx,
                )
            timing_pos = 1

        if timing_pos >= len(lines) or _CUE_ARROW not in lines[timing_pos]:
            raise TranscriptParseError(
                f"Missing SRT timing arrow in cue {cue_idx}",
                format_name="srt",
                line_number=expected_idx,
            )

        left, _, right = lines[timing_pos].partition(_CUE_ARROW)
        try:
            start_sec = parse_timecode(left)
            end_sec = parse_timecode(right.strip().split()[0])
        except Exception as exc:
            raise TranscriptParseError(
                f"Invalid SRT timecode line: {lines[timing_pos]!r}",
                format_name="srt",
                line_number=expected_idx,
                cause=exc,
            ) from exc

        if end_sec < start_sec:
            raise TranscriptParseError(
                f"SRT cue {cue_idx} ends before it starts ({start_sec} > {end_sec})",
                format_name="srt",
                line_number=expected_idx,
            )

        body = " ".join(lines[timing_pos + 1 :])
        speaker_name, text = _split_speaker(body, default_speaker)
        speaker_id = slugify(speaker_name, fallback="speaker")
        if speaker_id not in speakers_by_id:
            speakers_by_id[speaker_id] = Speaker(speaker_id=speaker_id, display_name=speaker_name)

        segments.append(
            TranscriptSegment(
                segment_id=f"srt-{int(cue_idx):04d}",
                speaker_id=speaker_id,
                start_seconds=start_sec,
                end_seconds=end_sec,
                text=text,
            )
        )

    return segments, list(speakers_by_id.values())


def format_srt(
    segments: Iterable[TranscriptSegment],
    *,
    speakers: Iterable[Speaker] = (),
    include_speakers: bool = False,
) -> str:
    """Serialize transcript segments as a valid SubRip (SRT) document."""
    names = {s.speaker_id: s.display_name for s in speakers}
    ordered = sorted(segments, key=lambda s: (s.start_seconds, s.end_seconds))
    blocks: list[str] = []

    for idx, seg in enumerate(ordered, start=1):
        start_ts = format_srt_timecode(seg.start_seconds)
        end_ts = format_srt_timecode(seg.end_seconds)
        text = seg.text
        if include_speakers:
            label = names.get(seg.speaker_id, seg.speaker_id)
            text = f"{label}: {text}"
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}")

    return "\n\n".join(blocks) + ("\n" if blocks else "")


class SrtLoader:
    """TranscriptLoader for SubRip ``.srt`` subtitle files."""

    supported_extensions: tuple[str, ...] = (".srt",)

    def __init__(self, *, strict_indices: bool = False) -> None:
        self.strict_indices = strict_indices

    def can_load(self, path: Path) -> bool:
        """Return True if ``path`` has an ``.srt`` extension."""
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path, *, title: str | None = None) -> Meeting:
        """Load and parse an SRT file into a :class:`Meeting` aggregate."""
        content = path.read_text(encoding="utf-8")
        segments, speakers = parse_srt_text(content, strict_indices=self.strict_indices)
        meeting_title = title or path.stem.replace("_", " ").replace("-", " ").title()
        return Meeting(
            meeting_id=slugify(path.stem, fallback="srt-meeting"),
            title=meeting_title,
            source=MeetingSource.SRT,
            speakers=tuple(speakers),
            segments=tuple(segments),
            metadata={"source_path": str(path)},
        )


def write_srt_file(path: str | Path, meeting: Meeting, *, include_speakers: bool = False) -> Path:
    """Write a :class:`Meeting` transcript to an ``.srt`` file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = format_srt(
        meeting.segments,
        speakers=meeting.speakers,
        include_speakers=include_speakers,
    )
    target.write_text(content, encoding="utf-8")
    return target
