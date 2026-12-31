"""Open-question resolution tracking and blocker detection for transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


class QuestionStatus(str, Enum):
    """Resolution status inferred for a question raised during a meeting."""

    OPEN = "open"
    LIKELY_ANSWERED = "likely_answered"
    DEFERRED = "deferred"


@dataclass(frozen=True)
class OpenQuestion:
    """Question raised in a transcript together with inferred resolution status."""

    text: str
    asked_by: str
    status: QuestionStatus
    start: float
    end: float
    confidence: float
    answer_snippet: str | None = None


@dataclass(frozen=True)
class BlockerItem:
    """Impediment or dependency blocking progress mentioned in the meeting."""

    description: str
    severity: str  # high | medium
    reported_by: str
    dependency: str | None
    start: float
    end: float
    confidence: float


@dataclass
class QuestionBlockerReport:
    """Combined open questions and blockers extracted from a transcript."""

    questions: list[OpenQuestion] = field(default_factory=list)
    blockers: list[BlockerItem] = field(default_factory=list)

    @property
    def unresolved_questions(self) -> list[OpenQuestion]:
        """Return questions that remain open or deferred."""
        return [q for q in self.questions if q.status != QuestionStatus.LIKELY_ANSWERED]


_SENT_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "can", "could", "would",
    "should", "does", "did", "will", "about", "you", "your", "our", "they", "there",
})
_QUESTION_START_RE = re.compile(
    r"(?i)^(?:who|what|when|where|why|how|can|could|should|would|is|are|do|does|did|will|have|has)\b"
)
_DEFERRAL_RE = re.compile(
    r"(?i)\b(?:let'?s\s+check|get\s+back\s+to|circle\s+back|not\s+sure\s+yet|tbd|follow\s+up\s+offline|need\s+to\s+verify)\b"
)
_BLOCKER_RE = re.compile(
    r"(?i)\b(?:blocked\s+(?:by|on)|blocker(?:\s+is)?|waiting\s+(?:on|for)|stuck\s+on|depends?\s+on|cannot\s+proceed\s+until|holding\s+(?:us|this)\s+up)\s*([^.?!]{4,})"
)
_CRITICAL_BLOCKER_RE = re.compile(r"(?i)\b(?:critical|production|outage|launch|deadline|stop[- ]ship|urgent)\b")


def _content_terms(text: str) -> set[str]:
    return {w.casefold() for w in _WORD_RE.findall(text) if w.casefold() not in _STOPWORDS}


class QuestionBlockerDetector:
    """Detect unanswered questions and active blockers inside meeting transcripts."""

    name = "questions_blockers"
    version = "1.0.0"

    def __init__(self, *, answer_lookahead: int = 3, overlap_threshold: float = 0.25) -> None:
        self.answer_lookahead = max(1, answer_lookahead)
        self.overlap_threshold = overlap_threshold

    def _classify_question(
        self,
        question_text: str,
        asker: str,
        utterances: Sequence[TranscriptUtterance],
        utt_idx: int,
    ) -> tuple[QuestionStatus, str | None]:
        q_terms = _content_terms(question_text)
        window = utterances[utt_idx + 1 : utt_idx + 1 + self.answer_lookahead]
        for reply in window:
            if _DEFERRAL_RE.search(reply.text):
                return QuestionStatus.DEFERRED, reply.text.strip()[:140]
            if reply.speaker == asker or reply.text.strip().endswith("?"):
                continue
            r_terms = _content_terms(reply.text)
            if not q_terms:
                continue
            overlap = len(q_terms & r_terms) / len(q_terms)
            if overlap >= self.overlap_threshold or re.match(r"(?i)^(?:yes|no|yeah|nope|correct|exactly)\b", reply.text.strip()):
                return QuestionStatus.LIKELY_ANSWERED, reply.text.strip()[:140]
        return QuestionStatus.OPEN, None

    def detect(self, utterances: Sequence[TranscriptUtterance]) -> QuestionBlockerReport:
        """Scan utterances for open questions and blockers."""
        report = QuestionBlockerReport()
        for idx, utt in enumerate(utterances):
            for sentence in _SENT_SPLIT_RE.split(utt.text.strip()):
                sent = sentence.strip()
                if not sent:
                    continue
                is_question = sent.endswith("?") or (
                    bool(_QUESTION_START_RE.match(sent)) and len(sent.split()) >= 5 and "open question" in utt.text.casefold()
                )
                if is_question and len(sent.split()) >= 4:
                    status, snippet = self._classify_question(sent, utt.speaker, utterances, idx)
                    report.questions.append(
                        OpenQuestion(
                            text=sent,
                            asked_by=utt.speaker,
                            status=status,
                            start=utt.start,
                            end=utt.end,
                            confidence=0.88 if sent.endswith("?") else 0.72,
                            answer_snippet=snippet,
                        )
                    )

                blocker_match = _BLOCKER_RE.search(sent)
                if blocker_match:
                    dependency = blocker_match.group(1).strip(" ,;:-")
                    severity = "high" if _CRITICAL_BLOCKER_RE.search(sent) else "medium"
                    report.blockers.append(
                        BlockerItem(
                            description=sent,
                            severity=severity,
                            reported_by=utt.speaker,
                            dependency=dependency,
                            start=utt.start,
                            end=utt.end,
                            confidence=0.86 if severity == "high" else 0.78,
                        )
                    )
        return report

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Analyze a meeting request and emit question and blocker findings."""
        report = self.detect(request.utterances)
        findings: list[AnalysisFinding] = []
        for q in report.unresolved_questions:
            findings.append(
                AnalysisFinding(
                    kind="open_question",
                    text=q.text,
                    confidence=q.confidence,
                    speaker=q.asked_by,
                    start=q.start,
                    end=q.end,
                    attributes={"status": q.status.value, "answer_snippet": q.answer_snippet},
                )
            )
        for b in report.blockers:
            findings.append(
                AnalysisFinding(
                    kind="blocker",
                    text=b.description,
                    confidence=b.confidence,
                    speaker=b.reported_by,
                    start=b.start,
                    end=b.end,
                    attributes={"severity": b.severity, "dependency": b.dependency},
                )
            )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=tuple(findings),
            metrics={
                "total_questions": len(report.questions),
                "open_question_count": len(report.unresolved_questions),
                "blocker_count": len(report.blockers),
            },
            summary=(
                f"Found {len(report.unresolved_questions)} unresolved question(s) "
                f"and {len(report.blockers)} blocker(s)."
            ),
        )
