"""Deadline extraction and relative-date resolution anchored to meeting dates."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY_RE = re.compile(
    r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b"
)
_WEEKDAY_RE = re.compile(
    r"(?i)\b(this|next|by)?\s*(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tues?|wed|thurs?|fri)\b"
)
_OFFSET_RE = re.compile(r"(?i)\bin\s+(\d+|a|an)\s+(day|days|week|weeks|month|months)\b")
_KEYWORD_RE = re.compile(r"(?i)\b(today|eod|end of day|tomorrow|eow|end of week|eom|end of month|next week|next month)\b")
_QUARTER_RE = re.compile(r"(?i)\b(?:by|end of)?\s*Q([1-4])(?:\s*(\d{4}))?\b")


@dataclass(frozen=True)
class ResolvedDeadline:
    """Extracted time phrase resolved to a concrete calendar date."""

    raw_phrase: str
    resolved_date: date
    resolution_rule: str
    urgency: str
    speaker: str
    context: str
    start: float
    end: float

    @property
    def iso_date(self) -> str:
        """ISO-8601 `YYYY-MM-DD` representation of the resolved deadline."""
        return self.resolved_date.isoformat()


def _parse_anchor(raw: str | None) -> date:
    if not raw:
        return date.today()
    candidate = raw.strip()
    try:
        return datetime.fromisoformat(candidate.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(candidate[:10])
        except ValueError:
            return date.today()


def _next_weekday(anchor: date, target: int, force_next_week: bool) -> date:
    delta = (target - anchor.weekday()) % 7
    if delta == 0:
        delta = 7
    elif force_next_week and delta < 7:
        delta += 7 if anchor.weekday() < target else 0
    return anchor + timedelta(days=delta)


def _add_months(anchor: date, months: int) -> date:
    total = (anchor.month - 1) + months
    year = anchor.year + total // 12
    month = (total % 12) + 1
    day = min(anchor.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _classify_urgency(resolved: date, anchor: date) -> str:
    days_left = (resolved - anchor).days
    if days_left <= 2:
        return "critical"
    if days_left <= 7:
        return "soon"
    if days_left <= 30:
        return "upcoming"
    return "later"


class DeadlineResolver:
    """Extract deadline phrases from meeting speech and resolve them to calendar dates."""

    name = "deadline_resolver"
    version = "1.0.0"

    def resolve_in_text(
        self,
        text: str,
        *,
        anchor_date: date,
        speaker: str = "Unknown",
        start: float = 0.0,
        end: float = 0.0,
    ) -> list[ResolvedDeadline]:
        """Find and resolve all date/deadline expressions inside `text`."""
        found: list[ResolvedDeadline] = []
        used_spans: list[tuple[int, int]] = []

        def _claim(span_start: int, span_end: int) -> bool:
            if any(not (span_end <= s or span_start >= e) for s, e in used_spans):
                return False
            used_spans.append((span_start, span_end))
            return True

        for match in _ISO_DATE_RE.finditer(text):
            try:
                resolved = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            except ValueError:
                continue
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0), resolved, "iso_date", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        for match in _MONTH_DAY_RE.finditer(text):
            month = _MONTHS[match.group(1).casefold()]
            day = int(match.group(2))
            year = int(match.group(3)) if match.group(3) else anchor_date.year
            try:
                resolved = date(year, month, day)
            except ValueError:
                continue
            if not match.group(3) and resolved < anchor_date:
                try:
                    resolved = date(year + 1, month, day)
                except ValueError:
                    continue
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0), resolved, "month_day", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        for match in _OFFSET_RE.finditer(text):
            qty_raw = match.group(1).casefold()
            qty = 1 if qty_raw in {"a", "an"} else int(qty_raw)
            unit = match.group(2).casefold()
            if unit.startswith("day"):
                resolved = anchor_date + timedelta(days=qty)
            elif unit.startswith("week"):
                resolved = anchor_date + timedelta(weeks=qty)
            else:
                resolved = _add_months(anchor_date, qty)
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0), resolved, "relative_offset", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        for match in _KEYWORD_RE.finditer(text):
            phrase = match.group(1).casefold()
            if phrase in {"today", "eod", "end of day"}:
                resolved = anchor_date
            elif phrase == "tomorrow":
                resolved = anchor_date + timedelta(days=1)
            elif phrase in {"eow", "end of week"}:
                days_to_fri = 4 - anchor_date.weekday()
                resolved = anchor_date + timedelta(days=days_to_fri if days_to_fri >= 0 else 7 + days_to_fri)
            elif phrase in {"eom", "end of month"}:
                last_day = calendar.monthrange(anchor_date.year, anchor_date.month)[1]
                resolved = date(anchor_date.year, anchor_date.month, last_day)
            elif phrase == "next week":
                resolved = anchor_date + timedelta(days=7 - anchor_date.weekday())
            else:
                resolved = _add_months(anchor_date, 1).replace(day=1)
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0), resolved, "keyword", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        for match in _WEEKDAY_RE.finditer(text):
            modifier = (match.group(1) or "").casefold()
            target = _WEEKDAYS[match.group(2).casefold()]
            resolved = _next_weekday(anchor_date, target, force_next_week=(modifier == "next"))
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0).strip(), resolved, "weekday", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        for match in _QUARTER_RE.finditer(text):
            quarter = int(match.group(1))
            year = int(match.group(2)) if match.group(2) else anchor_date.year
            end_month = quarter * 3
            last_day = calendar.monthrange(year, end_month)[1]
            resolved = date(year, end_month, last_day)
            if not match.group(2) and resolved < anchor_date:
                last_day = calendar.monthrange(year + 1, end_month)[1]
                resolved = date(year + 1, end_month, last_day)
            if _claim(match.start(), match.end()):
                found.append(ResolvedDeadline(match.group(0).strip(), resolved, "quarter_end", _classify_urgency(resolved, anchor_date), speaker, text[:140], start, end))

        found.sort(key=lambda d: d.resolved_date)
        return found

    def resolve_transcript(
        self,
        utterances: Sequence[TranscriptUtterance],
        *,
        anchor_date: date,
    ) -> list[ResolvedDeadline]:
        """Resolve all deadline mentions across a transcript ordered chronologically."""
        results: list[ResolvedDeadline] = []
        for utt in utterances:
            results.extend(
                self.resolve_in_text(
                    utt.text,
                    anchor_date=anchor_date,
                    speaker=utt.speaker,
                    start=utt.start,
                    end=utt.end,
                )
            )
        results.sort(key=lambda d: (d.resolved_date, d.start))
        return results

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Analyze meeting utterances and return resolved deadline findings."""
        anchor = _parse_anchor(request.metadata.started_at)
        deadlines = self.resolve_transcript(request.utterances, anchor_date=anchor)
        findings = tuple(
            AnalysisFinding(
                kind="deadline",
                text=f"{d.raw_phrase} -> {d.iso_date}",
                confidence=0.9 if d.resolution_rule == "iso_date" else 0.8,
                speaker=d.speaker,
                start=d.start,
                end=d.end,
                attributes={
                    "raw_phrase": d.raw_phrase,
                    "iso_date": d.iso_date,
                    "urgency": d.urgency,
                    "rule": d.resolution_rule,
                },
            )
            for d in deadlines
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "deadline_count": len(deadlines),
                "critical_count": sum(1 for d in deadlines if d.urgency == "critical"),
                "anchor_date": anchor.isoformat(),
            },
            summary=f"Resolved {len(deadlines)} deadline mention(s) relative to {anchor.isoformat()}.",
        )
