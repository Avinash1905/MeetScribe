"""Meeting CRUD, audio upload, and transcript routes for MeetScribe API."""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional

from meetscribe.api.app import MeetScribeStore, utc_now_iso
from meetscribe.api.schemas import (
    MeetingCreateRequest,
    MeetingResponse,
    SpeakerSegment,
    TranscriptResponse,
    UploadAudioRequest,
    UploadAudioResponse,
    model_to_dict,
    validate_export_format,
)

try:
    from fastapi import APIRouter, HTTPException, Query

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    HAS_FASTAPI = False


def _format_timestamp_ms(ms: int, sep: str = ".") -> str:
    total_seconds, millis = divmod(max(0, int(ms)), 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{millis:03d}"


def parse_transcript_lines(text: str, default_speaker: str = "Speaker 1") -> List[Dict[str, Any]]:
    """Convert raw multi-line transcript text into timed speaker segments."""
    segments: List[Dict[str, Any]] = []
    cursor_ms = 0
    speaker_pattern = re.compile(r"^([A-Za-z][A-Za-z0-9 _.-]{0,40}):\s*(.+)$")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = speaker_pattern.match(line)
        if match:
            speaker, content = match.group(1).strip(), match.group(2).strip()
        else:
            speaker, content = default_speaker, line
        duration_ms = max(2500, min(20000, len(content.split()) * 420))
        seg = SpeakerSegment(
            id=f"seg_{uuid.uuid4().hex[:10]}",
            speaker=speaker,
            start_ms=cursor_ms,
            end_ms=cursor_ms + duration_ms,
            text=content,
            confidence=0.95,
        )
        segments.append(model_to_dict(seg))
        cursor_ms += duration_ms + 300
    return segments


def format_transcript_export(
    meeting: Dict[str, Any],
    segments: List[Dict[str, Any]],
    fmt: str = "json",
) -> str:
    """Render transcript segments as JSON string, WebVTT, SRT, or Markdown."""
    normalized = validate_export_format(fmt)
    if normalized == "json":
        import json

        return json.dumps({"meeting": meeting, "segments": segments}, indent=2)
    if normalized == "vtt":
        lines = ["WEBVTT", ""]
        for seg in segments:
            start = _format_timestamp_ms(seg["start_ms"], sep=".")
            end = _format_timestamp_ms(seg["end_ms"], sep=".")
            lines.append(f"{start} --> {end}")
            lines.append(f"<v {seg['speaker']}>{seg['text']}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    if normalized == "srt":
        lines = []
        for idx, seg in enumerate(segments, start=1):
            start = _format_timestamp_ms(seg["start_ms"], sep=",")
            end = _format_timestamp_ms(seg["end_ms"], sep=",")
            lines.append(str(idx))
            lines.append(f"{start} --> {end}")
            lines.append(f"{seg['speaker']}: {seg['text']}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    # markdown
    lines = [f"# {meeting.get('title', 'Meeting Transcript')}", ""]
    for seg in segments:
        ts = _format_timestamp_ms(seg["start_ms"], sep=".")[:8]
        lines.append(f"- **[{ts}] {seg['speaker']}:** {seg['text']}")
    return "\n".join(lines) + "\n"


def create_meeting(store: MeetScribeStore, payload: Dict[str, Any] | MeetingCreateRequest, actor: str = "api") -> Dict[str, Any]:
    req = payload if isinstance(payload, MeetingCreateRequest) else MeetingCreateRequest(**payload)
    meeting_id = f"mtg_{uuid.uuid4().hex[:10]}"
    meeting = MeetingResponse(
        id=meeting_id,
        title=req.title.strip(),
        status="created",
        created_at=utc_now_iso(),
        scheduled_at=req.scheduled_at,
        participants=list(req.participants),
        tags=list(req.tags),
        language=req.language,
    )
    record = model_to_dict(meeting)
    with store._lock:
        store.meetings[meeting_id] = record
        store.transcripts[meeting_id] = []
    store.record_audit("meeting.created", actor=actor, resource_type="meeting", resource_id=meeting_id)
    return record


def list_meetings(store: MeetScribeStore, tag: Optional[str] = None, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    with store._lock:
        items = list(store.meetings.values())
    if tag:
        items = [m for m in items if tag in m.get("tags", [])]
    items.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    total = len(items)
    sliced = items[max(0, offset) : max(0, offset) + max(1, limit)]
    return {"items": sliced, "total": total}


def get_meeting(store: MeetScribeStore, meeting_id: str) -> Dict[str, Any]:
    with store._lock:
        meeting = store.meetings.get(meeting_id)
    if meeting is None:
        raise KeyError(f"Meeting not found: {meeting_id}")
    return dict(meeting)


def delete_meeting(store: MeetScribeStore, meeting_id: str, actor: str = "api") -> Dict[str, Any]:
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        store.meetings.pop(meeting_id)
        store.transcripts.pop(meeting_id, None)
        store.summaries.pop(meeting_id, None)
        for aid in [k for k, v in store.action_items.items() if v.get("meeting_id") == meeting_id]:
            store.action_items.pop(aid, None)
    store.record_audit("meeting.deleted", actor=actor, resource_type="meeting", resource_id=meeting_id)
    return {"deleted": True, "meeting_id": meeting_id}


def upload_audio(
    store: MeetScribeStore,
    meeting_id: str,
    payload: Dict[str, Any] | UploadAudioRequest,
    actor: str = "api",
) -> Dict[str, Any]:
    req = payload if isinstance(payload, UploadAudioRequest) else UploadAudioRequest(**payload)
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        meeting = store.meetings[meeting_id]
        meeting["audio_filename"] = req.filename
        meeting["audio_bytes"] = req.size_bytes
        if req.duration_seconds:
            meeting["duration_seconds"] = req.duration_seconds
        segments: List[Dict[str, Any]] = []
        if req.transcript_text:
            segments = parse_transcript_lines(req.transcript_text)
            store.transcripts[meeting_id] = segments
            meeting["segment_count"] = len(segments)
            if not meeting.get("duration_seconds") and segments:
                meeting["duration_seconds"] = round(segments[-1]["end_ms"] / 1000.0, 2)
            meeting["status"] = "transcribed"
        else:
            meeting["status"] = "uploaded"
    store.record_audit(
        "audio.uploaded",
        actor=actor,
        resource_type="meeting",
        resource_id=meeting_id,
        metadata={"filename": req.filename, "size_bytes": req.size_bytes, "segments_created": len(segments)},
    )
    resp = UploadAudioResponse(
        meeting_id=meeting_id,
        audio_filename=req.filename,
        size_bytes=req.size_bytes,
        status=meeting["status"],
        segments_created=len(segments),
    )
    return model_to_dict(resp)


def get_transcript(store: MeetScribeStore, meeting_id: str) -> Dict[str, Any]:
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        segments = list(store.transcripts.get(meeting_id, []))
    full_text = "\n".join(f"{seg['speaker']}: {seg['text']}" for seg in segments)
    resp = TranscriptResponse(
        meeting_id=meeting_id,
        segments=[SpeakerSegment(**s) for s in segments],
        full_text=full_text,
        word_count=sum(len(s["text"].split()) for s in segments),
    )
    return model_to_dict(resp)


def update_transcript_segment(
    store: MeetScribeStore,
    meeting_id: str,
    segment_id: str,
    updates: Dict[str, Any],
    actor: str = "api",
) -> Dict[str, Any]:
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        segments = store.transcripts.get(meeting_id, [])
        for seg in segments:
            if seg["id"] == segment_id:
                for key in ("speaker", "text", "start_ms", "end_ms"):
                    if key in updates and updates[key] is not None:
                        seg[key] = updates[key]
                store.record_audit(
                    "transcript.segment_updated",
                    actor=actor,
                    resource_type="segment",
                    resource_id=segment_id,
                )
                return dict(seg)
    raise KeyError(f"Segment not found: {segment_id}")


def export_transcript(store: MeetScribeStore, meeting_id: str, fmt: str = "vtt") -> Dict[str, Any]:
    meeting = get_meeting(store, meeting_id)
    with store._lock:
        segments = list(store.transcripts.get(meeting_id, []))
    content = format_transcript_export(meeting, segments, fmt=fmt)
    return {"meeting_id": meeting_id, "format": fmt.lower(), "content": content}


def build_meetings_router(store: MeetScribeStore) -> Any:
    """Return a FastAPI APIRouter when FastAPI is installed, else fallback route specs."""
    if not HAS_FASTAPI:
        return [
            {"method": "GET", "path": "/api/v1/meetings", "handler": lambda tag=None, limit=50, offset=0: list_meetings(store, tag, limit, offset)},
            {"method": "POST", "path": "/api/v1/meetings", "handler": lambda payload: create_meeting(store, payload)},
        ]

    router = APIRouter(prefix="/api/v1/meetings", tags=["meetings"])

    @router.get("")
    def _list(tag: Optional[str] = None, limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0)) -> Dict[str, Any]:
        return list_meetings(store, tag=tag, limit=limit, offset=offset)

    @router.post("", status_code=201)
    def _create(payload: MeetingCreateRequest) -> Dict[str, Any]:
        return create_meeting(store, payload)

    @router.get("/{meeting_id}")
    def _get(meeting_id: str) -> Dict[str, Any]:
        try:
            return get_meeting(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/{meeting_id}")
    def _delete(meeting_id: str) -> Dict[str, Any]:
        try:
            return delete_meeting(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/{meeting_id}/audio")
    def _upload(meeting_id: str, payload: UploadAudioRequest) -> Dict[str, Any]:
        try:
            return upload_audio(store, meeting_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/{meeting_id}/transcript")
    def _transcript(meeting_id: str) -> Dict[str, Any]:
        try:
            return get_transcript(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.patch("/{meeting_id}/transcript/{segment_id}")
    def _patch_segment(meeting_id: str, segment_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return update_transcript_segment(store, meeting_id, segment_id, updates)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/{meeting_id}/export")
    def _export(meeting_id: str, format: str = "vtt") -> Dict[str, Any]:
        try:
            return export_transcript(store, meeting_id, fmt=format)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
