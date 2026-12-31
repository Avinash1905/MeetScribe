"""JSON transcript importer normalizing Zoom, Microsoft Teams, and Google Meet schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from meetscribe.core.exceptions import TranscriptParseError
from meetscribe.core.models import Meeting, MeetingSource, Speaker, TranscriptSegment
from meetscribe.core.utils import parse_timecode, slugify


def _to_seconds(value: Any, *, field_name: str) -> float:
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str):
        text = value.strip()
        if text.replace(".", "", 1).isdigit():
            return max(0.0, float(text))
        return parse_timecode(text)
    raise TranscriptParseError(
        f"Unsupported timestamp value for '{field_name}': {value!r}",
        format_name="json",
    )


def detect_json_platform(payload: dict[str, Any]) -> MeetingSource:
    """Heuristically identify whether a JSON transcript came from Zoom, Teams, or Meet."""
    if "transcript_entries" in payload or ("meeting_uuid" in payload and "topic" in payload):
        return MeetingSource.ZOOM
    if "callRecords" in payload or "utterances" in payload and any(
        isinstance(u, dict) and ("speakerName" in u or "startDateTimeOffset" in u)
        for u in payload.get("utterances", [])
    ):
        return MeetingSource.TEAMS
    if "entries" in payload and any(
        isinstance(e, dict) and ("participant" in e or "startOffset" in e)
        for e in payload.get("entries", [])
    ):
        return MeetingSource.MEET
    platform = str(payload.get("platform") or payload.get("source") or "").strip().lower()
    if platform == "zoom":
        return MeetingSource.ZOOM
    if platform in {"teams", "ms_teams", "microsoft_teams"}:
        return MeetingSource.TEAMS
    if platform in {"meet", "google_meet"}:
        return MeetingSource.MEET
    raise TranscriptParseError(
        "Unable to detect JSON transcript platform (expected Zoom, Teams, or Meet schema)",
        format_name="json",
    )


def _register_speaker(
    registry: dict[str, Speaker],
    name: str,
    *,
    email: str | None = None,
    role: str | None = None,
) -> str:
    display = name.strip() or "Unknown Speaker"
    speaker_id = slugify(display, fallback="speaker")
    if speaker_id not in registry:
        registry[speaker_id] = Speaker(
            speaker_id=speaker_id,
            display_name=display,
            email=email,
            role=role,
        )
    return speaker_id


def _parse_zoom(payload: dict[str, Any], *, title: str | None) -> Meeting:
    entries = payload.get("transcript_entries") or payload.get("entries") or []
    speakers: dict[str, Speaker] = {}
    segments: list[TranscriptSegment] = []

    for idx, entry in enumerate(entries, start=1):
        speaker_name = str(entry.get("speaker") or entry.get("user_name") or "Unknown Speaker")
        speaker_id = _register_speaker(speakers, speaker_name, email=entry.get("email"))
        start = _to_seconds(entry.get("start_time", entry.get("start", 0.0)), field_name="start_time")
        end_raw = entry.get("end_time", entry.get("end", start))
        end = max(start, _to_seconds(end_raw, field_name="end_time"))
        text = str(entry.get("text") or "").strip()
        segments.append(
            TranscriptSegment(
                segment_id=f"zoom-{idx:04d}",
                speaker_id=speaker_id,
                start_seconds=start,
                end_seconds=end,
                text=text,
                confidence=entry.get("confidence"),
            )
        )

    meeting_title = title or str(payload.get("topic") or "Zoom Meeting")
    meeting_id = slugify(str(payload.get("meeting_uuid") or meeting_title), fallback="zoom-meeting")
    return Meeting(
        meeting_id=meeting_id,
        title=meeting_title,
        source=MeetingSource.ZOOM,
        speakers=tuple(speakers.values()),
        segments=tuple(segments),
        metadata={"platform": "zoom"},
    )


def _parse_teams(payload: dict[str, Any], *, title: str | None) -> Meeting:
    entries = payload.get("utterances") or payload.get("transcript") or []
    speakers: dict[str, Speaker] = {}
    segments: list[TranscriptSegment] = []

    for idx, entry in enumerate(entries, start=1):
        speaker_name = str(entry.get("speakerName") or entry.get("speaker") or "Unknown Speaker")
        speaker_id = _register_speaker(speakers, speaker_name, email=entry.get("speakerEmail"))
        start_raw = entry.get("startOffset", entry.get("startDateTimeOffset", 0.0))
        start = _to_seconds(start_raw, field_name="startOffset")
        end_raw = entry.get("endOffset", entry.get("end", start + float(entry.get("durationSeconds", 0.0))))
        end = max(start, _to_seconds(end_raw, field_name="endOffset"))
        text = str(entry.get("text") or entry.get("content") or "").strip()
        segments.append(
            TranscriptSegment(
                segment_id=f"teams-{idx:04d}",
                speaker_id=speaker_id,
                start_seconds=start,
                end_seconds=end,
                text=text,
                language=str(entry.get("language") or "en"),
            )
        )

    meeting_title = title or str(payload.get("title") or payload.get("subject") or "Teams Meeting")
    meeting_id = slugify(str(payload.get("id") or meeting_title), fallback="teams-meeting")
    return Meeting(
        meeting_id=meeting_id,
        title=meeting_title,
        source=MeetingSource.TEAMS,
        speakers=tuple(speakers.values()),
        segments=tuple(segments),
        metadata={"platform": "teams"},
    )


def _parse_meet(payload: dict[str, Any], *, title: str | None) -> Meeting:
    entries = payload.get("entries") or []
    speakers: dict[str, Speaker] = {}
    segments: list[TranscriptSegment] = []

    for idx, entry in enumerate(entries, start=1):
        participant = entry.get("participant")
        if isinstance(participant, dict):
            speaker_name = str(participant.get("displayName") or participant.get("name") or "Unknown")
            email = participant.get("email")
        else:
            speaker_name = str(participant or entry.get("speaker") or "Unknown")
            email = None
        speaker_id = _register_speaker(speakers, speaker_name, email=email)
        start = _to_seconds(entry.get("startOffset", entry.get("start", 0.0)), field_name="startOffset")
        end = max(start, _to_seconds(entry.get("endOffset", entry.get("end", start)), field_name="endOffset"))
        text = str(entry.get("text") or "").strip()
        segments.append(
            TranscriptSegment(
                segment_id=f"meet-{idx:04d}",
                speaker_id=speaker_id,
                start_seconds=start,
                end_seconds=end,
                text=text,
                language=str(entry.get("languageCode") or "en"),
            )
        )

    meeting_title = title or str(payload.get("title") or payload.get("meetingName") or "Google Meet")
    meeting_id = slugify(str(payload.get("conferenceId") or meeting_title), fallback="meet-meeting")
    return Meeting(
        meeting_id=meeting_id,
        title=meeting_title,
        source=MeetingSource.MEET,
        speakers=tuple(speakers.values()),
        segments=tuple(segments),
        metadata={"platform": "meet"},
    )


def import_json_transcript(
    payload: dict[str, Any],
    *,
    platform: MeetingSource | None = None,
    title: str | None = None,
) -> Meeting:
    """Normalize a parsed JSON dict from Zoom, Teams, or Meet into a :class:`Meeting`."""
    detected = platform or detect_json_platform(payload)
    if detected is MeetingSource.ZOOM:
        return _parse_zoom(payload, title=title)
    if detected is MeetingSource.TEAMS:
        return _parse_teams(payload, title=title)
    if detected is MeetingSource.MEET:
        return _parse_meet(payload, title=title)
    raise TranscriptParseError(
        f"Unsupported JSON transcript platform: {detected}",
        format_name="json",
    )


class JsonTranscriptLoader:
    """TranscriptLoader reading JSON exports from Zoom, Teams, or Google Meet."""

    supported_extensions: tuple[str, ...] = (".json",)

    def __init__(self, *, platform: MeetingSource | None = None) -> None:
        self.platform = platform

    def can_load(self, path: Path) -> bool:
        """Return True if ``path`` has a ``.json`` extension."""
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path, *, title: str | None = None) -> Meeting:
        """Read and normalize a JSON transcript file into a :class:`Meeting`."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TranscriptParseError(
                f"Invalid JSON in transcript file {path}: {exc}",
                format_name="json",
                line_number=exc.lineno,
                cause=exc,
            ) from exc
        if not isinstance(raw, dict):
            raise TranscriptParseError(
                "JSON transcript root must be an object",
                format_name="json",
            )
        return import_json_transcript(raw, platform=self.platform, title=title or path.stem)
