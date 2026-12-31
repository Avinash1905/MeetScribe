"""RFC 5545 iCalendar (.ics) parser and recording-to-event matcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Sequence

_WORD_RE = re.compile(r"[a-z0-9]+")


def _unfold_ics_lines(raw: str) -> list[str]:
    """Unfold RFC 5545 continuation lines beginning with space or tab."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    unfolded: list[str] = []
    for line in normalized.split("\n"):
        if (line.startswith(" ") or line.startswith("\t")) and unfolded:
            unfolded[-1] += line[1:]
        elif line:
            unfolded.append(line)
    return unfolded


def _unescape_text(value: str) -> str:
    return (
        value.replace(r"\N", "\n")
        .replace(r"\n", "\n")
        .replace(r"\,", ",")
        .replace(r"\;", ";")
        .replace(r"\\", "\\")
    )


def _parse_ics_datetime(value: str) -> datetime:
    """Parse common iCalendar DATE or DATE-TIME formats into UTC datetimes."""
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        return datetime.strptime(cleaned, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    if "T" in cleaned:
        if len(cleaned) >= 15:
            return datetime.strptime(cleaned[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        return datetime.strptime(cleaned[:13], "%Y%m%dT%H%M").replace(tzinfo=timezone.utc)
    return datetime.strptime(cleaned[:8], "%Y%m%d").replace(tzinfo=timezone.utc)


def _split_property(line: str) -> tuple[str, dict[str, str], str]:
    """Split an ICS line into `(name, params, value)`."""
    if ":" not in line:
        return line.upper(), {}, ""
    left, value = line.split(":", 1)
    parts = left.split(";")
    name = parts[0].upper()
    params: dict[str, str] = {}
    for segment in parts[1:]:
        if "=" in segment:
            key, pval = segment.split("=", 1)
            params[key.upper()] = pval.strip('"')
    return name, params, value


def _extract_email(value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower().startswith("mailto:"):
        return cleaned[7:].strip().lower()
    return cleaned.lower()


@dataclass(frozen=True, slots=True)
class CalendarAttendee:
    """Attendee or organizer parsed from a `VEVENT` block."""

    email: str
    display_name: str = ""
    role: str = ""
    rsvp: str = ""


@dataclass(frozen=True, slots=True)
class CalendarEvent:
    """Parsed calendar event used to enrich MeetScribe recordings."""

    uid: str
    summary: str
    start: datetime
    end: datetime
    description: str = ""
    location: str = ""
    organizer: CalendarAttendee | None = None
    attendees: tuple[CalendarAttendee, ...] = ()
    status: str = "CONFIRMED"
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> int:
        """Scheduled event length in seconds."""
        return max(0, int((self.end - self.start).total_seconds()))

    @property
    def participant_names(self) -> tuple[str, ...]:
        """Display names (falling back to email) of all unique participants."""
        seen: set[str] = set()
        names: list[str] = []
        all_people = (
            ((self.organizer,) if self.organizer else ()) + self.attendees
        )
        for person in all_people:
            key = person.email or person.display_name
            if not key or key in seen:
                continue
            seen.add(key)
            names.append(person.display_name or person.email)
        return tuple(names)


@dataclass(frozen=True, slots=True)
class EventMatch:
    """Scored match between a recording timestamp/title and a `CalendarEvent`."""

    event: CalendarEvent
    score: float
    overlap_seconds: int
    start_delta_seconds: float
    title_similarity: float


def parse_ics(ics_content: str) -> list[CalendarEvent]:
    """Parse all `VEVENT` components from an iCalendar payload."""
    lines = _unfold_ics_lines(ics_content)
    events: list[CalendarEvent] = []
    in_event = False
    props: dict[str, str] = {}
    attendees: list[CalendarAttendee] = []
    organizer: CalendarAttendee | None = None
    extra: dict[str, str] = {}

    for line in lines:
        upper = line.upper()
        if upper == "BEGIN:VEVENT":
            in_event = True
            props = {}
            attendees = []
            organizer = None
            extra = {}
            continue
        if upper == "END:VEVENT" and in_event:
            in_event = False
            start_raw = props.get("DTSTART")
            if not start_raw:
                continue
            start_dt = _parse_ics_datetime(start_raw)
            end_raw = props.get("DTEND")
            end_dt = _parse_ics_datetime(end_raw) if end_raw else start_dt
            events.append(
                CalendarEvent(
                    uid=props.get("UID", ""),
                    summary=_unescape_text(props.get("SUMMARY", "Untitled Meeting")),
                    start=start_dt,
                    end=max(start_dt, end_dt),
                    description=_unescape_text(props.get("DESCRIPTION", "")),
                    location=_unescape_text(props.get("LOCATION", "")),
                    organizer=organizer,
                    attendees=tuple(attendees),
                    status=props.get("STATUS", "CONFIRMED").upper(),
                    metadata=extra,
                )
            )
            continue
        if not in_event:
            continue

        name, params, value = _split_property(line)
        if name == "ORGANIZER":
            organizer = CalendarAttendee(
                email=_extract_email(value),
                display_name=params.get("CN", ""),
                role="CHAIR",
            )
        elif name == "ATTENDEE":
            attendees.append(
                CalendarAttendee(
                    email=_extract_email(value),
                    display_name=params.get("CN", ""),
                    role=params.get("ROLE", ""),
                    rsvp=params.get("PARTSTAT", ""),
                )
            )
        elif name in {"UID", "SUMMARY", "DTSTART", "DTEND", "DESCRIPTION", "LOCATION", "STATUS"}:
            props[name] = value
        else:
            extra[name] = _unescape_text(value)

    events.sort(key=lambda e: (e.start, e.uid))
    return events


def _title_similarity(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall(a.lower()))
    tb = set(_WORD_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_recording_to_events(
    recording_start: datetime,
    recording_duration_seconds: int,
    events: Sequence[CalendarEvent],
    recording_title: str = "",
    tolerance_seconds: int = 900,
) -> list[EventMatch]:
    """Rank candidate calendar events matching a recording window and title."""
    from datetime import timedelta

    rec_start = (
        recording_start.replace(tzinfo=timezone.utc)
        if recording_start.tzinfo is None
        else recording_start.astimezone(timezone.utc)
    )
    rec_end = rec_start + timedelta(seconds=max(0, recording_duration_seconds))
    matches: list[EventMatch] = []

    for event in events:
        if event.status == "CANCELLED":
            continue
        start_delta = abs((rec_start - event.start).total_seconds())
        overlap_start = max(rec_start, event.start)
        overlap_end = min(rec_end, event.end)
        overlap_sec = max(0, int((overlap_end - overlap_start).total_seconds()))

        if overlap_sec == 0 and start_delta > tolerance_seconds:
            continue

        denom = max(1, min(max(1, recording_duration_seconds), max(1, event.duration_seconds)))
        overlap_ratio = min(1.0, overlap_sec / denom)
        proximity = max(0.0, 1.0 - (start_delta / max(1, tolerance_seconds * 2)))
        title_sim = _title_similarity(recording_title, event.summary) if recording_title else 0.0

        score = 0.55 * overlap_ratio + 0.25 * proximity + 0.20 * title_sim
        matches.append(
            EventMatch(
                event=event,
                score=round(score, 4),
                overlap_seconds=overlap_sec,
                start_delta_seconds=start_delta,
                title_similarity=round(title_sim, 4),
            )
        )

    matches.sort(key=lambda m: (-m.score, m.start_delta_seconds))
    return matches
