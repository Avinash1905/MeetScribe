"""Composite meeting effectiveness scorecard and coaching recommendations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


def _letter_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


@dataclass(frozen=True)
class DimensionScore:
    """Normalized score (0–100) for one meeting-quality dimension."""

    dimension: str
    score: float
    weight: float
    rationale: str


@dataclass
class MeetingScorecard:
    """Complete effectiveness evaluation across all quality dimensions."""

    meeting_id: str
    meeting_title: str
    overall_score: float
    grade: str
    dimensions: list[DimensionScore] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    speaker_shares: dict[str, float] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Render the scorecard as a readable Markdown report."""
        lines = [
            f"# Meeting Scorecard: {self.meeting_title}",
            "",
            f"**Overall Score:** {self.overall_score:.1f}/100 (**Grade {self.grade}**)",
            "",
            "| Dimension | Score | Weight | Notes |",
            "| --- | --- | --- | --- |",
        ]
        for dim in self.dimensions:
            lines.append(f"| {dim.dimension} | {dim.score:.1f} | {dim.weight:.0%} | {dim.rationale} |")
        if self.recommendations:
            lines.extend(["", "## Coaching Recommendations"])
            for tip in self.recommendations:
                lines.append(f"- {tip}")
        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scorecard to a JSON-compatible dictionary."""
        return {
            "meeting_id": self.meeting_id,
            "meeting_title": self.meeting_title,
            "overall_score": round(self.overall_score, 2),
            "grade": self.grade,
            "dimensions": [
                {
                    "dimension": d.dimension,
                    "score": round(d.score, 2),
                    "weight": d.weight,
                    "rationale": d.rationale,
                }
                for d in self.dimensions
            ],
            "recommendations": list(self.recommendations),
            "speaker_shares": dict(self.speaker_shares),
        }


class MeetingEffectivenessScorer:
    """Evaluate overall meeting health from transcript dynamics and analyzer metrics."""

    name = "meeting_scorecard"
    version = "1.0.0"

    DEFAULT_WEIGHTS: Mapping[str, float] = {
        "participation_balance": 0.25,
        "actionability": 0.25,
        "decision_clarity": 0.20,
        "time_discipline": 0.15,
        "transcript_quality": 0.15,
    }

    def __init__(self, weights: Mapping[str, float] | None = None) -> None:
        raw = dict(weights or self.DEFAULT_WEIGHTS)
        total = sum(raw.values())
        if total <= 0:
            raise ValueError("Dimension weights must sum to a positive number.")
        self.weights = {k: v / total for k, v in raw.items()}

    def _speaker_shares(self, utterances: Sequence[TranscriptUtterance]) -> dict[str, float]:
        counts: Counter[str] = Counter()
        for utt in utterances:
            counts[utt.speaker] += max(1, utt.word_count)
        total = sum(counts.values())
        if total == 0:
            return {}
        return {sp: round(cnt / total, 4) for sp, cnt in sorted(counts.items(), key=lambda i: -i[1])}

    def _score_participation(self, shares: Mapping[str, float]) -> DimensionScore:
        n = len(shares)
        if n <= 1:
            score = 40.0 if n == 1 else 0.0
            note = "Single speaker dominated the meeting." if n == 1 else "No speech captured."
        else:
            entropy = -sum(p * math.log(p) for p in shares.values() if p > 0)
            normalized = entropy / math.log(n)
            max_share = max(shares.values())
            dominance_penalty = max(0.0, (max_share - 0.55) * 40.0)
            score = max(0.0, min(100.0, normalized * 100.0 - dominance_penalty))
            note = f"{n} speakers; largest share {max_share:.0%}."
        return DimensionScore("participation_balance", round(score, 2), self.weights["participation_balance"], note)

    def _score_actionability(self, utterances: Sequence[TranscriptUtterance], hints: Mapping[str, Any]) -> DimensionScore:
        action_count = int(hints.get("action_item_count", 0))
        if action_count == 0 and utterances:
            text = " ".join(u.text.casefold() for u in utterances)
            action_count = sum(text.count(cue) for cue in ("action item", "i'll ", "we need to", "follow up"))
        owned = int(hints.get("owned_count", action_count))
        base = min(80.0, action_count * 22.0)
        ownership_bonus = (owned / action_count) * 20.0 if action_count > 0 else 0.0
        score = min(100.0, base + ownership_bonus)
        return DimensionScore(
            "actionability",
            round(score, 2),
            self.weights["actionability"],
            f"{action_count} action signal(s) detected ({owned} owned).",
        )

    def _score_decisions(self, utterances: Sequence[TranscriptUtterance], hints: Mapping[str, Any]) -> DimensionScore:
        decision_count = int(hints.get("decision_count", 0))
        if decision_count == 0 and utterances:
            text = " ".join(u.text.casefold() for u in utterances)
            decision_count = sum(text.count(cue) for cue in ("decided", "agreed", "approved", "final call"))
        score = min(100.0, decision_count * 32.0 + (20.0 if decision_count >= 1 else 0.0))
        return DimensionScore(
            "decision_clarity",
            round(score, 2),
            self.weights["decision_clarity"],
            f"{decision_count} decision(s) recorded.",
        )

    def _score_time_discipline(self, request: AnalysisRequest, hints: Mapping[str, Any]) -> DimensionScore:
        if "adherence_score" in hints:
            score = float(hints["adherence_score"])
            note = f"Agenda adherence score {score:.0f}/100."
        elif request.metadata.scheduled_duration_minutes and request.utterances:
            actual_min = request.total_duration_seconds / 60.0
            scheduled = request.metadata.scheduled_duration_minutes
            ratio = actual_min / scheduled
            overrun = max(0.0, ratio - 1.0)
            score = max(0.0, min(100.0, 100.0 - overrun * 90.0))
            note = f"Actual {actual_min:.1f}m vs scheduled {scheduled:.0f}m."
        else:
            score = 75.0
            note = "No scheduled duration or agenda metrics supplied."
        return DimensionScore("time_discipline", round(score, 2), self.weights["time_discipline"], note)

    def _score_quality(self, utterances: Sequence[TranscriptUtterance]) -> DimensionScore:
        if not utterances:
            return DimensionScore("transcript_quality", 0.0, self.weights["transcript_quality"], "Empty transcript.")
        avg_conf = sum(u.confidence for u in utterances) / len(utterances)
        score = max(0.0, min(100.0, avg_conf * 100.0))
        return DimensionScore(
            "transcript_quality",
            round(score, 2),
            self.weights["transcript_quality"],
            f"Mean ASR confidence {avg_conf:.0%}.",
        )

    def score(
        self,
        request: AnalysisRequest,
        *,
        signals: Mapping[str, Any] | None = None,
    ) -> MeetingScorecard:
        """Compute a weighted meeting effectiveness scorecard with coaching tips."""
        hints = dict(signals or {})
        shares = self._speaker_shares(request.utterances)
        dimensions = [
            self._score_participation(shares),
            self._score_actionability(request.utterances, hints),
            self._score_decisions(request.utterances, hints),
            self._score_time_discipline(request, hints),
            self._score_quality(request.utterances),
        ]
        overall = sum(d.score * d.weight for d in dimensions)

        tips: list[str] = []
        dim_map = {d.dimension: d.score for d in dimensions}
        if dim_map["participation_balance"] < 65:
            tips.append("Invite quieter attendees to weigh in and reduce monologue length.")
        if dim_map["actionability"] < 65:
            tips.append("End the meeting by assigning explicit owners and due dates to follow-ups.")
        if dim_map["decision_clarity"] < 60:
            tips.append("Verbally confirm key decisions and rationale so they are captured cleanly.")
        if dim_map["time_discipline"] < 70:
            tips.append("Time-box agenda items to prevent schedule drift and off-topic tangents.")
        if dim_map["transcript_quality"] < 80:
            tips.append("Improve microphone clarity or review low-confidence transcript segments.")

        return MeetingScorecard(
            meeting_id=request.metadata.meeting_id,
            meeting_title=request.metadata.title,
            overall_score=round(overall, 2),
            grade=_letter_grade(overall),
            dimensions=dimensions,
            recommendations=tips,
            speaker_shares=shares,
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run effectiveness scoring from an `AnalysisRequest` and optional hints."""
        hints = request.options.get("signals")
        card = self.score(request, signals=hints if isinstance(hints, Mapping) else None)
        findings = tuple(
            AnalysisFinding(
                kind="scorecard_dimension",
                text=f"{d.dimension}: {d.score:.1f}/100 ({d.rationale})",
                confidence=0.9,
                attributes={"dimension": d.dimension, "score": d.score, "weight": d.weight},
            )
            for d in card.dimensions
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "overall_score": card.overall_score,
                "grade": card.grade,
                "recommendation_count": len(card.recommendations),
            },
            summary=card.to_markdown(),
        )
