"""Action-item, owner, and priority extraction for meeting transcripts."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


class ActionPriority(str, Enum):
    """Urgency tier inferred for an extracted action item."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class ActionItem:
    """Structured follow-up task extracted from a meeting utterance."""

    task: str
    owner: str | None
    priority: ActionPriority
    confidence: float
    source_speaker: str
    start: float
    end: float
    due_hint: str | None = None


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_DUE_HINT_RE = re.compile(
    r"(?i)\b(?:by\s+(?:today|tomorrow|eod|eow|monday|tuesday|wednesday|thursday|friday|next\s+\w+|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\s+\d{1,2})|before\s+\w+(?:\s+\w+)?|in\s+\d+\s+(?:days?|weeks?|hours?)|end\s+of\s+(?:day|week|month))\b"
)
_HIGH_URGENCY_RE = re.compile(r"(?i)\b(?:asap|urgent|critical|blocker|immediately|today|eod|priority)\b")
_LOW_URGENCY_RE = re.compile(r"(?i)\b(?:eventually|whenever|low priority|nice to have|next quarter|someday)\b")

_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("self_commit", re.compile(r"(?i)\b(?:i(?:'ll| will)|i am going to|i can)\s+(?!think|agree|say|know|see|guess)([^.?!]{6,})"), 0.88),
    ("direct_assign", re.compile(r"(?i)\b([A-Z][a-z]+),?\s+(?:can|could|will|please)\s+(?:you\s+)?([^.?!]{6,})"), 0.84),
    ("action_tag", re.compile(r"(?i)\b(?:action item|todo|follow[- ]up|next step)[:\s]+([^.?!]{6,})"), 0.94),
    ("owner_assign", re.compile(r"(?i)\b([A-Z][a-z]+)\s+(?:will|to|needs to|should)\s+([^.?!]{6,})"), 0.80),
    ("team_obligation", re.compile(r"(?i)\b(?:we need to|we should|we(?:'ll| will)|let(?:'s| us))\s+([^.?!]{6,})"), 0.72),
)


def _clean_task(raw: str) -> str:
    task = " ".join(raw.strip(" ,;:-").split())
    if task and task[0].islower():
        task = task[0].upper() + task[1:]
    return task


def _resolve_participant(candidate: str, participants: Sequence[str]) -> str | None:
    target = candidate.strip().casefold()
    if not target or target in {"we", "they", "it", "this", "that", "everyone", "someone", "team"}:
        return None
    for name in participants:
        lower = name.casefold()
        if lower == target or lower.split()[0] == target:
            return name
    return candidate.strip().capitalize() if candidate[0].isupper() else None


class ActionItemExtractor:
    """Identify commitments, assignments, owners, and due-date hints in transcripts."""

    name = "action_items"
    version = "1.0.0"

    def __init__(self, *, min_confidence: float = 0.65, dedupe_threshold: float = 0.82) -> None:
        self.min_confidence = min_confidence
        self.dedupe_threshold = dedupe_threshold

    def _infer_priority(self, sentence: str) -> ActionPriority:
        if _HIGH_URGENCY_RE.search(sentence):
            return ActionPriority.HIGH
        if _LOW_URGENCY_RE.search(sentence):
            return ActionPriority.LOW
        return ActionPriority.MEDIUM

    def _match_sentence(
        self,
        sentence: str,
        utt: TranscriptUtterance,
        participants: Sequence[str],
    ) -> ActionItem | None:
        due_match = _DUE_HINT_RE.search(sentence)
        due_hint = due_match.group(0) if due_match else None
        priority = self._infer_priority(sentence)

        for kind, pattern, base_conf in _ACTION_PATTERNS:
            match = pattern.search(sentence)
            if not match:
                continue
            owner: str | None
            if kind == "self_commit":
                owner = utt.speaker
                task_text = match.group(1)
            elif kind in {"direct_assign", "owner_assign"}:
                owner = _resolve_participant(match.group(1), participants)
                task_text = match.group(2)
            elif kind == "action_tag":
                task_text = match.group(1)
                owner = None
                for name in participants:
                    first = name.split()[0]
                    if re.search(rf"\b{re.escape(first)}\b", task_text, re.IGNORECASE):
                        owner = name
                        break
            else:
                owner = "Team"
                task_text = match.group(1)

            cleaned = _clean_task(task_text)
            if len(cleaned.split()) < 3:
                continue
            conf = base_conf + (0.04 if owner and owner != "Team" else 0.0) + (0.04 if due_hint else 0.0)
            conf = min(0.99, round(conf, 4))
            if conf < self.min_confidence:
                continue
            return ActionItem(
                task=cleaned,
                owner=owner,
                priority=priority,
                confidence=conf,
                source_speaker=utt.speaker,
                start=utt.start,
                end=utt.end,
                due_hint=due_hint,
            )
        return None

    def _is_duplicate(self, item: ActionItem, existing: Sequence[ActionItem]) -> bool:
        target = item.task.casefold()
        for prev in existing:
            if SequenceMatcher(a=target, b=prev.task.casefold(), autojunk=False).ratio() >= self.dedupe_threshold:
                return True
        return False

    def extract(
        self,
        utterances: Sequence[TranscriptUtterance],
        *,
        participants: Sequence[str] = (),
    ) -> list[ActionItem]:
        """Extract deduplicated action items across all utterances."""
        roster = tuple(dict.fromkeys([*participants, *(u.speaker for u in utterances)]))
        items: list[ActionItem] = []

        for utt in utterances:
            for sentence in _SENT_SPLIT_RE.split(utt.text.strip()):
                candidate = self._match_sentence(sentence.strip(), utt, roster)
                if candidate is None:
                    continue
                if not self._is_duplicate(candidate, items):
                    items.append(candidate)
        return items

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Execute action-item extraction and emit standardized findings."""
        items = self.extract(request.utterances, participants=request.metadata.participants)
        findings = tuple(
            AnalysisFinding(
                kind="action_item",
                text=item.task,
                confidence=item.confidence,
                speaker=item.owner or item.source_speaker,
                start=item.start,
                end=item.end,
                attributes={
                    "owner": item.owner,
                    "priority": item.priority.value,
                    "due_hint": item.due_hint,
                    "source_speaker": item.source_speaker,
                },
            )
            for item in items
        )
        high_count = sum(1 for item in items if item.priority == ActionPriority.HIGH)
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "action_item_count": len(items),
                "high_priority_count": high_count,
                "owned_count": sum(1 for item in items if item.owner and item.owner != "Team"),
            },
            summary=f"Extracted {len(items)} action item(s) ({high_count} high priority).",
        )
