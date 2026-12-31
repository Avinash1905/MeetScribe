"""WebVTT (`.vtt`) subtitle parser, writer, and TranscriptLoader implementation."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from pathlib import Path

from meetscribe.core.exceptions import TranscriptParseError
from meetscribe.core.models import Meeting, MeetingSource, Speaker, TranscriptSegment
from meetscribe.core.utils import format_vtt_timecode, parse_timecode, slugify

_CUE_ARROW = "-->"
_VOICE_TAG_RE = re.compile(r"^\s*<v(?:\.[^>\s]+)?\s+([^>]+)>(.*?)</v>\s*$", re.DOTALL)
_VOICE_OPEN_RE = re.compile(r"^\s*<v(?:\.[^>\s]+)?\s+([^>]+)>(.*)$", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SPEAKER_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 .'\-]{0,40}):\s+(.+)$", re.DOTALL)


def _strip_markup(text: str) -> str:
    return html.unescape(_HTML_TAG_RE.sub("", text)).strip()


def _extract_speaker_and_text(raw_text: str, default_speaker: str) -> tuple[str, str]:
    match = _VOICE_TAG_RE.match(raw_text) or _VOICE_OPEN_RE.match(raw_text)
    if match:
        speaker = match.group(1).strip()
        cleaned = _strip_markup(match.group(2))
        return speaker or default_speaker, cleaned
    stripped = _strip_markup(raw_text)
    prefix = _SPEAKER_PREFIX_RE.match(stripped)
    if prefix:
        return prefix.group(1).strip(), prefix.group(2).strip()
    return default_speaker, stripped


def parse_vtt_text(
    content: str,
    *,
    default_speaker: str = "Speaker 1",
    require_header: bool = True,
) -> tuple[list[TranscriptSegment], list[Speaker]]:
    """Parse WebVTT content into transcript segments and discovered speakers."""
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", normalized.strip())
    if not blocks or not blocks[0]:
        if require_header:
            raise TranscriptParseError("Empty WebVTT content", format_name="vtt", line_number=1)
        return [], []

    header = blocks[0].splitlines()[0].strip()
    if require_header and not header.startswith("WEBVTT"):
        raise TranscriptParseError(
            f"Missing WEBVTT header, found {header!r}",
            format_name="vtt",
            line_number=1,
        )

    start_index = 1 if header.startswith("WEBVTT") else 0
    segments: list[TranscriptSegment] = []
    speakers_by_id: dict[str, Speaker] = {}

    for block_idx, block in enumerate(blocks[start_index:], start=1):
        lines = [line for line in block.splitlines() if line.strip() != ""]
        if not lines:
            continue
        first = lines[0].strip()
        if first.startswith("NOTE") or first.startswith("STYLE") or first.startswith("REGION"):
            continue

        cue_id: str | None = None
        timing_line_idx = 0
        if _CUE_ARROW not in lines[0]:
            if len(lines) < 2 or _CUE_ARROW not in lines[1]:
                raise TranscriptParseError(
                    f"Malformed WebVTT cue block: {lines[0]!r}",
                    format_name="vtt",
                    line_number=block_idx,
                )
            cue_id = lines[0].strip()
            timing_line_idx = 1

        timing_line = lines[timing_line_idx]
        left, _, right_full = timing_line.partition(_CUE_ARROW)
        right = right_full.strip().split()[0] if right_full.strip() else ""
        try:
            start_sec = parse_timecode(left)
            end_sec = parse_timecode(right)
        except Exception as exc:
            raise TranscriptParseError(
                f"Invalid WebVTT timecode range: {timing_line!r}",
                format_name="vtt",
                line_number=block_idx,
                cause=exc,
            ) from exc

        if end_sec < start_sec:
            raise TranscriptParseError(
                f"WebVTT cue ends before it starts ({start_sec} > {end_sec})",
                format_name="vtt",
                line_number=block_idx,
            )

        body = " ".join(line.strip() for line in lines[timing_line_idx + 1 :])
        speaker_name, text = _extract_speaker_and_text(body, default_speaker)
        speaker_id = slugify(speaker_name, fallback="speaker")
        if speaker_id not in speakers_by_id:
            speakers_by_id[speaker_id] = Speaker(speaker_id=speaker_id, display_name=speaker_name)

        segments.append(
            TranscriptSegment(
                segment_id=cue_id or f"vtt-{len(segments) + 1:04d}",
                speaker_id=speaker_id,
                start_seconds=start_sec,
                end_seconds=end_sec,
                text=text,
            )
        )

    return segments, list(speakers_by_id.values())


def format_vtt(
    segments: Iterable[TranscriptSegment],
    *,
    speakers: Iterable[Speaker] = (),
    include_voice_tags: bool = True,
    header_note: str | None = None,
) -> str:
    """Serialize transcript segments into valid WebVTT text."""
    speaker_names = {s.speaker_id: s.display_name for s in speakers}
    lines: list[str] = ["WEBVTT"]
    if header_note:
        lines.append(f"NOTE {header_note}")
    lines.append("")

    ordered = sorted(segments, key=lambda s: (s.start_seconds, s.end_seconds))
    for idx, seg in enumerate(ordered, start=1):
        start_ts = format_vtt_timecode(seg.start_seconds)
        end_ts = format_vtt_timecode(seg.end_seconds)
        lines.append(str(idx))
        lines.append(f"{start_ts} --> {end_ts}")
        if include_voice_tags:
            label = speaker_names.get(seg.speaker_id, seg.speaker_id)
            lines.append(f"<v {label}>{seg.text}</v>")
        else:
            lines.append(seg.text)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class VttLoader:
    """TranscriptLoader for WebVTT subtitle files."""

    supported_extensions: tuple[str, ...] = (".vtt",)

    def __init__(self, *, require_header: bool = True) -> None:
        self.require_header = require_header

    def can_load(self, path: Path) -> bool:
        """Return True if ``path`` has a ``.vtt`` suffix."""
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path, *, title: str | None = None) -> Meeting:
        """Read and parse a WebVTT file into a :class:`Meeting`."""
        content = path.read_text(encoding="utf-8")
        segments, speakers = parse_vtt_text(content, require_header=self.require_header)
        meeting_title = title or path.stem.replace("_", " ").replace("-", " ").title()
        return Meeting(
            meeting_id=slugify(path.stem, fallback="vtt-meeting"),
            title=meeting_title,
            source=MeetingSource.VTT,
            speakers=tuple(speakers),
            segments=tuple(segments),
            metadata={"source_path": str(path)},
        )


def write_vtt_file(path: str | Path, meeting: Meeting, *, include_voice_tags: bool = True) -> Path:
    """Write a :class:`Meeting` transcript to a ``.vtt`` file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = format_vtt(
        meeting.segments,
        speakers=meeting.speakers,
        include_voice_tags=include_voice_tags,
        header_note=meeting.title,
    )
    target.write_text(content, encoding="utf-8")
    return target
