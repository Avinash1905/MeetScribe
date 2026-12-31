"""Decision-log extraction and rationale linking for meeting transcripts."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


class DecisionStatus(str, Enum):
    """Lifecycle status inferred for a recorded decision."""

    APPROVED = "approved"
    REJECTED = "rejected"
    DEFERRED = "deferred"


@dataclass(frozen=True)
class DecisionRecord:
    """Decision entry linked with optional rationale and meeting timestamp."""

    decision_id: str
    statement: str
    status: DecisionStatus
    rationale: str | None
    speaker: str
    start: float
    end: float
    confidence: float


_DECISION_PATTERNS: tuple[tuple[DecisionStatus, re.Pattern[str], float], ...] = (
    (
        DecisionStatus.APPROVED,
        re.compile(r"(?i)\b(?:we(?:'ve| have)?\s+decided|decision(?:\s+is)?|agreed\s+(?:to|on|that)|approved|let'?s\s+go\s+with|final\s+call(?:\s+is)?)\s*[:\-]?\s*([^.?!]{6,})"),
        0.88,
    ),
    (
        DecisionStatus.REJECTED,
        re.compile(r"(?i)\b(?:decided\s+not\s+to|we(?:'ll| will)\s+(?:skip|drop|reject|hold\s+off\s+on)|ruled\s+out|not\s+going\s+forward\s+with)\s+([^.?!]{5,})"),
        0.86,
    ),
    (
        DecisionStatus.DEFERRED,
        re.compile(r"(?i)\b(?:let'?s\s+defer|table\s+this|revisit\s+(?:this|it)|push\s+(?:this|the\s+decision)\s+to|park\s+(?:this|it)\s+for)\s*([^.?!]{4,})"),
        0.82,
    ),
)

_RATIONALE_INLINE_RE = re.compile(
    r"(?i)\b(?:because|since|given\s+that|due\s+to|so\s+that|as\s+it)\s+([^.?!]{5,})"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class DecisionExtractor:
    """Extract structured decisions and attach supporting rationale clauses."""

    name = "decision_log"
    version = "1.0.0"

    def __init__(self, *, dedupe_threshold: float = 0.80, lookback_window: int = 2) -> None:
        self.dedupe_threshold = dedupe_threshold
        self.lookback_window = max(0, lookback_window)

    def _find_rationale(
        self,
        sentence: str,
        utterances: Sequence[TranscriptUtterance],
        current_idx: int,
    ) -> str | None:
        inline = _RATIONALE_INLINE_RE.search(sentence)
        if inline:
            return inline.group(1).strip(" ,;:")

        start_idx = max(0, current_idx - self.lookback_window)
        end_idx = min(len(utterances), current_idx + 2)
        for idx in range(start_idx, end_idx):
            if idx == current_idx:
                continue
            match = _RATIONALE_INLINE_RE.search(utterances[idx].text)
            if match:
                return match.group(1).strip(" ,;:")
        return None

    def _is_duplicate(self, statement: str, records: Sequence[DecisionRecord]) -> bool:
        key = statement.casefold()
        for existing in records:
            if SequenceMatcher(a=key, b=existing.statement.casefold(), autojunk=False).ratio() >= self.dedupe_threshold:
                return True
        return False

    def extract(self, utterances: Sequence[TranscriptUtterance]) -> list[DecisionRecord]:
        """Extract deduplicated decisions and link rationales from neighboring turns."""
        records: list[DecisionRecord] = []
        for idx, utt in enumerate(utterances):
            for sentence in _SENT_SPLIT_RE.split(utt.text.strip()):
                sent = sentence.strip()
                if not sent:
                    continue
                for status, pattern, base_conf in _DECISION_PATTERNS:
                    match = pattern.search(sent)
                    if not match:
                        continue
                    statement = " ".join(match.group(1).strip(" ,;:-").split())
                    if len(statement.split()) < 2:
                        continue
                    if self._is_duplicate(statement, records):
                        break
                    rationale = self._find_rationale(sent, utterances, idx)
                    conf = min(0.98, round(base_conf + (0.05 if rationale else 0.0), 4))
                    records.append(
                        DecisionRecord(
                            decision_id=f"DEC-{len(records) + 1:03d}",
                            statement=statement[0].upper() + statement[1:],
                            status=status,
                            rationale=rationale,
                            speaker=utt.speaker,
                            start=utt.start,
                            end=utt.end,
                            confidence=conf,
                        )
                    )
                    break
        return records

    def to_markdown(self, records: Sequence[DecisionRecord]) -> str:
        """Render extracted decisions as a concise Markdown table."""
        if not records:
            return "_No formal decisions detected._\n"
        lines = [
            "| ID | Status | Decision | Rationale | Owner/Speaker |",
            "| --- | --- | --- | --- | --- |",
        ]
        for rec in records:
            rationale = rec.rationale or "—"
            lines.append(
                f"| {rec.decision_id} | {rec.status.value} | {rec.statement} | {rationale} | {rec.speaker} |"
            )
        return "\n".join(lines) + "\n"

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run decision extraction against an `AnalysisRequest`."""
        records = self.extract(request.utterances)
        findings = tuple(
            AnalysisFinding(
                kind="decision",
                text=rec.statement,
                confidence=rec.confidence,
                speaker=rec.speaker,
                start=rec.start,
                end=rec.end,
                attributes={
                    "decision_id": rec.decision_id,
                    "status": rec.status.value,
                    "rationale": rec.rationale,
                },
            )
            for rec in records
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "decision_count": len(records),
                "approved_count": sum(1 for r in records if r.status == DecisionStatus.APPROVED),
                "deferred_count": sum(1 for r in records if r.status == DecisionStatus.DEFERRED),
                "with_rationale_count": sum(1 for r in records if r.rationale),
            },
            summary=self.to_markdown(records),
        )
