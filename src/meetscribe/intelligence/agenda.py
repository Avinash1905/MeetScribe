"""Agenda coverage tracking and planned-vs-actual time-drift scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "about", "our", "your", "team", "review", "update", "discuss", "meeting", "plan",
    "item", "items", "next", "new", "will", "should", "need", "into", "over",
})


def _terms(text: str) -> set[str]:
    return {tok.casefold() for tok in _TOKEN_RE.findall(text) if tok.casefold() not in _STOPWORDS}


@dataclass(frozen=True)
class AgendaItemSpec:
    """Planned agenda entry with optional time allocation in minutes."""

    title: str
    planned_minutes: float | None = None
    keywords: tuple[str, ...] = ()

    def match_terms(self) -> set[str]:
        """Return lowercase keyword set used to match transcript utterances."""
        combined = _terms(self.title)
        combined.update(kw.casefold() for kw in self.keywords if kw.strip())
        return combined


@dataclass(frozen=True)
class AgendaItemOutcome:
    """Measured coverage and timing drift for a single planned agenda item."""

    title: str
    covered: bool
    matched_utterances: int
    planned_minutes: float | None
    actual_minutes: float
    drift_minutes: float | None
    first_seen_time: float | None
    match_score: float


@dataclass
class AgendaScoreReport:
    """Overall agenda adherence and time-management scorecard."""

    outcomes: list[AgendaItemOutcome] = field(default_factory=list)
    coverage_ratio: float = 0.0
    off_agenda_ratio: float = 0.0
    total_drift_minutes: float = 0.0
    adherence_score: int = 0
    skipped_items: list[str] = field(default_factory=list)


class AgendaCoverageScorer:
    """Score how thoroughly a meeting followed its agenda and time budget."""

    name = "agenda_coverage"
    version = "1.0.0"

    def __init__(self, *, min_match_score: float = 0.25, min_utterances_for_coverage: int = 1) -> None:
        self.min_match_score = min_match_score
        self.min_utterances_for_coverage = max(1, min_utterances_for_coverage)

    def _utterance_score(self, utt_terms: set[str], item_terms: set[str]) -> float:
        if not utt_terms or not item_terms:
            return 0.0
        overlap = utt_terms & item_terms
        if not overlap:
            return 0.0
        recall = len(overlap) / len(item_terms)
        precision = len(overlap) / len(utt_terms)
        return (0.75 * recall) + (0.25 * precision)

    def score(
        self,
        utterances: Sequence[TranscriptUtterance],
        agenda: Sequence[AgendaItemSpec],
        *,
        scheduled_duration_minutes: float | None = None,
    ) -> AgendaScoreReport:
        """Evaluate utterance alignment and time drift against planned agenda items."""
        if not agenda:
            return AgendaScoreReport(adherence_score=100 if utterances else 0)

        item_terms_list = [spec.match_terms() for spec in agenda]
        assigned_utts: list[list[TranscriptUtterance]] = [[] for _ in agenda]
        best_scores: list[list[float]] = [[] for _ in agenda]
        off_agenda_duration = 0.0
        total_spoken_duration = 0.0

        for utt in utterances:
            dur = utt.duration or max(2.0, utt.word_count * 0.4)
            total_spoken_duration += dur
            u_terms = _terms(utt.text)

            best_idx = -1
            best_score = 0.0
            for idx, a_terms in enumerate(item_terms_list):
                sc = self._utterance_score(u_terms, a_terms)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx

            if best_idx >= 0 and best_score >= self.min_match_score:
                assigned_utts[best_idx].append(utt)
                best_scores[best_idx].append(best_score)
            else:
                off_agenda_duration += dur

        outcomes: list[AgendaItemOutcome] = []
        skipped: list[str] = []
        default_alloc = (
            scheduled_duration_minutes / len(agenda)
            if scheduled_duration_minutes and scheduled_duration_minutes > 0
            else None
        )
        abs_drifts: list[float] = []

        for spec, matches, scores in zip(agenda, assigned_utts, best_scores):
            covered = len(matches) >= self.min_utterances_for_coverage
            actual_sec = sum(u.duration or max(2.0, u.word_count * 0.4) for u in matches)
            actual_min = round(actual_sec / 60.0, 2)
            planned = spec.planned_minutes if spec.planned_minutes is not None else default_alloc
            drift = round(actual_min - planned, 2) if planned is not None else None
            if drift is not None:
                abs_drifts.append(abs(drift))
            if not covered:
                skipped.append(spec.title)
            outcomes.append(
                AgendaItemOutcome(
                    title=spec.title,
                    covered=covered,
                    matched_utterances=len(matches),
                    planned_minutes=round(planned, 2) if planned is not None else None,
                    actual_minutes=actual_min,
                    drift_minutes=drift,
                    first_seen_time=matches[0].start if matches else None,
                    match_score=round(sum(scores) / len(scores), 4) if scores else 0.0,
                )
            )

        coverage_ratio = (len(agenda) - len(skipped)) / len(agenda)
        off_agenda_ratio = (off_agenda_duration / total_spoken_duration) if total_spoken_duration > 0 else 0.0
        total_drift = sum(abs_drifts)

        if scheduled_duration_minutes and scheduled_duration_minutes > 0:
            drift_penalty = min(30.0, (total_drift / scheduled_duration_minutes) * 25.0)
        else:
            drift_penalty = min(20.0, total_drift * 1.5)
        raw_score = (coverage_ratio * 65.0) + ((1.0 - off_agenda_ratio) * 35.0) - drift_penalty
        adherence = max(0, min(100, int(round(raw_score))))

        return AgendaScoreReport(
            outcomes=outcomes,
            coverage_ratio=round(coverage_ratio, 4),
            off_agenda_ratio=round(off_agenda_ratio, 4),
            total_drift_minutes=round(total_drift, 2),
            adherence_score=adherence,
            skipped_items=skipped,
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Compute agenda coverage and drift from `request.metadata.agenda_items`."""
        custom_specs = request.options.get("agenda_specs")
        if custom_specs:
            specs = list(custom_specs)
        else:
            specs = [AgendaItemSpec(title=item) for item in request.metadata.agenda_items]

        report = self.score(
            request.utterances,
            specs,
            scheduled_duration_minutes=request.metadata.scheduled_duration_minutes,
        )
        findings = tuple(
            AnalysisFinding(
                kind="agenda_item",
                text=f"{outcome.title} ({'covered' if outcome.covered else 'skipped'})",
                confidence=outcome.match_score if outcome.covered else 0.9,
                start=outcome.first_seen_time,
                attributes={
                    "covered": outcome.covered,
                    "actual_minutes": outcome.actual_minutes,
                    "planned_minutes": outcome.planned_minutes,
                    "drift_minutes": outcome.drift_minutes,
                    "matched_utterances": outcome.matched_utterances,
                },
            )
            for outcome in report.outcomes
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "coverage_ratio": report.coverage_ratio,
                "off_agenda_ratio": report.off_agenda_ratio,
                "total_drift_minutes": report.total_drift_minutes,
                "adherence_score": report.adherence_score,
            },
            summary=(
                f"Agenda adherence {report.adherence_score}/100 "
                f"({report.coverage_ratio:.0%} covered, {len(report.skipped_items)} skipped)."
            ),
        )
