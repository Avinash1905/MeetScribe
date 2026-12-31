"""Risk, compliance, and escalation keyword detection for meeting transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Mapping, Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


class RiskSeverity(str, Enum):
    """Severity classification for a detected risk signal."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RiskCategory(str, Enum):
    """Domain category for risk and escalation findings."""

    SECURITY = "security"
    COMPLIANCE = "compliance"
    SCHEDULE = "schedule"
    BUDGET = "budget"
    TECHNICAL = "technical"
    CUSTOMER = "customer"
    ESCALATION = "escalation"


_CATEGORY_PATTERNS: dict[RiskCategory, tuple[tuple[re.Pattern[str], int], ...]] = {
    RiskCategory.SECURITY: (
        (re.compile(r"(?i)\b(?:breach|data leak|compromised|unauthorized access|vulnerability|cve-\d{4}-\d+)\b"), 90),
        (re.compile(r"(?i)\b(?:exposed|credential|secret key|phishing|attack surface|pen[- ]?test)\b"), 65),
    ),
    RiskCategory.COMPLIANCE: (
        (re.compile(r"(?i)\b(?:gdpr|hipaa|soc\s?2|pci[- ]?dss|audit failure|regulatory fine|non[- ]compliant)\b"), 80),
        (re.compile(r"(?i)\b(?:legal review|privacy concern|retention policy|subpoena|compliance)\b"), 55),
    ),
    RiskCategory.SCHEDULE: (
        (re.compile(r"(?i)\b(?:miss(?:ed|ing)?\s+(?:the\s+)?deadline|slip(?:ping|ped)?\s+schedule|stop[- ]ship|launch delay)\b"), 78),
        (re.compile(r"(?i)\b(?:behind schedule|overdue|delayed|push back launch|bottleneck)\b"), 52),
    ),
    RiskCategory.BUDGET: (
        (re.compile(r"(?i)\b(?:over budget|cost overrun|funding cut|freeze spend|revenue drop)\b"), 72),
        (re.compile(r"(?i)\b(?:exceeds? estimate|pricing pushback|expensive|budget risk)\b"), 48),
    ),
    RiskCategory.TECHNICAL: (
        (re.compile(r"(?i)\b(?:outage|sev[- ]?[01]|data loss|production down|catastrophic|single point of failure)\b"), 92),
        (re.compile(r"(?i)\b(?:regression|rollback|downtime|latency spike|memory leak|tech debt|flaky)\b"), 54),
    ),
    RiskCategory.CUSTOMER: (
        (re.compile(r"(?i)\b(?:churn|cancel(?:ing|lation)?|contract termination|sla breach|lawsuit)\b"), 84),
        (re.compile(r"(?i)\b(?:unhappy customer|complaint|renewal risk|refund|escalation ticket)\b"), 58),
    ),
    RiskCategory.ESCALATION: (
        (re.compile(r"(?i)\b(?:escalat(?:e|ed|ing|ion)|page on[- ]call|wake up|executive visibility|vp attention)\b"), 76),
        (re.compile(r"(?i)\b(?:urgent|emergency|red alert|war room|immediate attention)\b"), 60),
    ),
}

_MITIGATION_RE = re.compile(r"(?i)\b(?:mitigated|resolved|already fixed|false alarm|no risk|handled|covered)\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _severity_from_score(score: int) -> RiskSeverity:
    if score >= 82:
        return RiskSeverity.CRITICAL
    if score >= 62:
        return RiskSeverity.HIGH
    if score >= 40:
        return RiskSeverity.MEDIUM
    return RiskSeverity.LOW


@dataclass(frozen=True)
class RiskSignal:
    """Detected risk or escalation occurrence with category and severity score."""

    category: RiskCategory
    severity: RiskSeverity
    score: int
    matched_term: str
    excerpt: str
    speaker: str
    start: float
    end: float
    mitigated: bool = False


@dataclass
class RiskReport:
    """Summary risk posture computed across a meeting transcript."""

    signals: list[RiskSignal] = field(default_factory=list)
    overall_score: int = 0
    overall_severity: RiskSeverity = RiskSeverity.LOW
    category_counts: dict[str, int] = field(default_factory=dict)

    @property
    def active_signals(self) -> list[RiskSignal]:
        """Return risk signals that were not explicitly marked mitigated."""
        return [sig for sig in self.signals if not sig.mitigated]


class RiskEscalationDetector:
    """Detect weighted risk keywords, escalations, and mitigation cues in speech."""

    name = "risk_escalation"
    version = "1.0.0"

    def __init__(
        self,
        *,
        custom_terms: Mapping[str, tuple[RiskCategory, int]] | None = None,
        mitigation_discount: float = 0.5,
    ) -> None:
        self.mitigation_discount = min(1.0, max(0.0, mitigation_discount))
        self._custom_patterns: list[tuple[RiskCategory, re.Pattern[str], int]] = []
        if custom_terms:
            for term, (category, score) in custom_terms.items():
                self._custom_patterns.append(
                    (category, re.compile(rf"(?i)\b{re.escape(term)}\b"), max(1, min(100, score)))
                )

    def detect(self, utterances: Sequence[TranscriptUtterance]) -> RiskReport:
        """Scan utterances for risk and escalation indicators."""
        signals: list[RiskSignal] = []
        counts: dict[str, int] = {}

        for utt in utterances:
            for sentence in _SENT_SPLIT_RE.split(utt.text.strip()):
                sent = sentence.strip()
                if not sent:
                    continue
                mitigated = bool(_MITIGATION_RE.search(sent))
                seen_categories: set[RiskCategory] = set()

                for category, rules in _CATEGORY_PATTERNS.items():
                    for pattern, base_score in rules:
                        match = pattern.search(sent)
                        if not match:
                            continue
                        adjusted = int(round(base_score * (self.mitigation_discount if mitigated else 1.0)))
                        signals.append(
                            RiskSignal(
                                category=category,
                                severity=_severity_from_score(adjusted),
                                score=adjusted,
                                matched_term=match.group(0),
                                excerpt=sent[:180],
                                speaker=utt.speaker,
                                start=utt.start,
                                end=utt.end,
                                mitigated=mitigated,
                            )
                        )
                        counts[category.value] = counts.get(category.value, 0) + 1
                        seen_categories.add(category)
                        break

                for category, pattern, base_score in self._custom_patterns:
                    if category in seen_categories:
                        continue
                    match = pattern.search(sent)
                    if match:
                        adjusted = int(round(base_score * (self.mitigation_discount if mitigated else 1.0)))
                        signals.append(
                            RiskSignal(
                                category=category,
                                severity=_severity_from_score(adjusted),
                                score=adjusted,
                                matched_term=match.group(0),
                                excerpt=sent[:180],
                                speaker=utt.speaker,
                                start=utt.start,
                                end=utt.end,
                                mitigated=mitigated,
                            )
                        )
                        counts[category.value] = counts.get(category.value, 0) + 1

        active = [s for s in signals if not s.mitigated]
        if not signals:
            overall = 0
        elif not active:
            overall = min(35, max(s.score for s in signals))
        else:
            top = sorted((s.score for s in active), reverse=True)
            overall = min(100, int(round(top[0] + sum(top[1:4]) * 0.12)))

        return RiskReport(
            signals=signals,
            overall_score=overall,
            overall_severity=_severity_from_score(overall),
            category_counts=dict(sorted(counts.items())),
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Analyze meeting transcript for risks and emit standardized findings."""
        report = self.detect(request.utterances)
        findings = tuple(
            AnalysisFinding(
                kind="risk",
                text=f"[{sig.category.value}:{sig.severity.value}] {sig.excerpt}",
                confidence=round(min(0.98, 0.55 + sig.score / 220.0), 4),
                speaker=sig.speaker,
                start=sig.start,
                end=sig.end,
                attributes={
                    "category": sig.category.value,
                    "severity": sig.severity.value,
                    "score": sig.score,
                    "matched_term": sig.matched_term,
                    "mitigated": sig.mitigated,
                },
            )
            for sig in report.signals
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "risk_count": len(report.signals),
                "active_risk_count": len(report.active_signals),
                "overall_risk_score": report.overall_score,
                "overall_severity": report.overall_severity.value,
            },
            summary=(
                f"Risk posture: {report.overall_severity.value} ({report.overall_score}/100) "
                f"with {len(report.active_signals)} active signal(s)."
            ),
        )
