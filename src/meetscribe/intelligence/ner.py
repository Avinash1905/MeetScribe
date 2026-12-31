"""Rule- and dictionary-based named entity recognition for meeting transcripts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Iterable, Mapping, Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


class EntityType(str, Enum):
    """Supported meeting entity categories."""

    PERSON = "PERSON"
    ORG = "ORG"
    MONEY = "MONEY"
    PERCENT = "PERCENT"
    TICKET = "TICKET"
    URL = "URL"
    EMAIL = "EMAIL"
    DURATION = "DURATION"
    PRODUCT = "PRODUCT"


@dataclass(frozen=True)
class EntityMention:
    """Single entity span detected in a meeting utterance."""

    text: str
    entity_type: EntityType
    start_char: int
    end_char: int
    speaker: str
    start_time: float
    end_time: float
    confidence: float


@dataclass
class NERReport:
    """Aggregated entity mentions and deduplicated entity counts."""

    mentions: list[EntityMention] = field(default_factory=list)
    counts_by_type: dict[str, int] = field(default_factory=dict)
    unique_entities: dict[str, list[str]] = field(default_factory=dict)


_REGEX_RULES: tuple[tuple[EntityType, re.Pattern[str], int, float], ...] = (
    (EntityType.EMAIL, re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), 100, 0.98),
    (EntityType.URL, re.compile(r"https?://[^\s,)>\]\"']+"), 95, 0.96),
    (EntityType.TICKET, re.compile(r"\b[A-Z]{2,8}-\d{1,6}\b"), 90, 0.92),
    (EntityType.MONEY, re.compile(r"(?:[$€£]\s?\d+(?:[.,]\d+)?(?:\s?(?:k|m|b|million|billion|thousand))?|\b\d+(?:[.,]\d+)?\s?(?:USD|EUR|GBP|dollars)\b)", re.IGNORECASE), 88, 0.93),
    (EntityType.PERCENT, re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent)\b", re.IGNORECASE), 85, 0.94),
    (EntityType.DURATION, re.compile(r"\b\d+(?:\.\d+)?\s?(?:minutes?|mins?|hours?|hrs?|days?|weeks?|sprints?|quarters?)\b", re.IGNORECASE), 75, 0.84),
    (
        EntityType.ORG,
        re.compile(r"\b(?:[A-Z][A-Za-z0-9&]+(?:\s+[A-Z][A-Za-z0-9&]+){0,3}\s+(?:Inc\.?|Corp\.?|LLC|Ltd\.?|Labs|Systems|Technologies|Solutions|Group))\b"),
        82,
        0.86,
    ),
    (
        EntityType.PERSON,
        re.compile(r"\b(?:(?:Mr|Ms|Mrs|Dr)\.\s+[A-Z][a-z]+|[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b"),
        60,
        0.68,
    ),
)

_NON_PERSON_BIGRAMS = frozenset({
    "new york", "san francisco", "next week", "next month", "last quarter",
    "open source", "machine learning", "action item", "pull request", "service level",
    "good morning", "great job", "thank you", "united states",
})


class MeetingNER:
    """Extract structured business and engineering entities from transcripts."""

    name = "meeting_ner"
    version = "1.0.0"

    def __init__(
        self,
        *,
        known_orgs: Iterable[str] = (),
        known_products: Iterable[str] = (),
        known_people: Iterable[str] = (),
    ) -> None:
        self._lexicon: list[tuple[EntityType, re.Pattern[str], int, float]] = []
        self._register_terms(EntityType.ORG, known_orgs, 92, 0.95)
        self._register_terms(EntityType.PRODUCT, known_products, 93, 0.95)
        self._register_terms(EntityType.PERSON, known_people, 94, 0.95)

    def _register_terms(
        self,
        entity_type: EntityType,
        terms: Iterable[str],
        priority: int,
        confidence: float,
    ) -> None:
        for raw in terms:
            term = raw.strip()
            if not term:
                continue
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            self._lexicon.append((entity_type, pattern, priority, confidence))

    def _extract_from_utterance(
        self,
        utt: TranscriptUtterance,
        participant_patterns: Sequence[tuple[str, re.Pattern[str]]],
    ) -> list[EntityMention]:
        candidates: list[tuple[int, int, int, EntityType, float, str]] = []
        text = utt.text

        for entity_type, pattern, priority, confidence in (*self._lexicon, *_REGEX_RULES):
            for match in pattern.finditer(text):
                raw = match.group(0).strip()
                if entity_type == EntityType.PERSON and raw.casefold() in _NON_PERSON_BIGRAMS:
                    continue
                candidates.append((match.start(), match.end(), priority, entity_type, confidence, raw))

        for name, pattern in participant_patterns:
            for match in pattern.finditer(text):
                candidates.append((match.start(), match.end(), 96, EntityType.PERSON, 0.96, name))

        candidates.sort(key=lambda item: (-item[2], -(item[1] - item[0]), item[0]))
        chosen: list[EntityMention] = []
        occupied: list[tuple[int, int]] = []

        for start, end, _prio, etype, conf, canonical in candidates:
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            occupied.append((start, end))
            chosen.append(
                EntityMention(
                    text=canonical,
                    entity_type=etype,
                    start_char=start,
                    end_char=end,
                    speaker=utt.speaker,
                    start_time=utt.start,
                    end_time=utt.end,
                    confidence=conf,
                )
            )
        chosen.sort(key=lambda m: m.start_char)
        return chosen

    def recognize(
        self,
        utterances: Sequence[TranscriptUtterance],
        *,
        participants: Sequence[str] = (),
    ) -> NERReport:
        """Recognize entities across all utterances and return aggregated counts."""
        roster = tuple(dict.fromkeys([*participants, *(u.speaker for u in utterances)]))
        participant_patterns = [
            (name, re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE))
            for name in roster
            if len(name.strip()) >= 2
        ]

        mentions: list[EntityMention] = []
        type_counts: Counter[str] = Counter()
        unique_map: dict[str, set[str]] = {}

        for utt in utterances:
            for mention in self._extract_from_utterance(utt, participant_patterns):
                mentions.append(mention)
                key = mention.entity_type.value
                type_counts[key] += 1
                unique_map.setdefault(key, set()).add(mention.text)

        return NERReport(
            mentions=mentions,
            counts_by_type=dict(sorted(type_counts.items())),
            unique_entities={k: sorted(v) for k, v in sorted(unique_map.items())},
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run named entity recognition on an `AnalysisRequest`."""
        report = self.recognize(request.utterances, participants=request.metadata.participants)
        findings = tuple(
            AnalysisFinding(
                kind=f"entity_{m.entity_type.value.lower()}",
                text=m.text,
                confidence=m.confidence,
                speaker=m.speaker,
                start=m.start_time,
                end=m.end_time,
                attributes={"entity_type": m.entity_type.value},
            )
            for m in report.mentions
        )
        metrics: dict[str, float | int | str] = {
            "total_mentions": len(report.mentions),
            "unique_entity_count": sum(len(v) for v in report.unique_entities.values()),
        }
        for key, count in report.counts_by_type.items():
            metrics[f"count_{key.lower()}"] = count
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics=metrics,
            summary=f"Extracted {len(report.mentions)} entity mention(s) across {len(report.counts_by_type)} type(s).",
        )
