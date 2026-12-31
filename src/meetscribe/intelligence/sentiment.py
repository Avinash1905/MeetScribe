"""Sentiment polarity and speaking-energy curve analyzer for transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import mean, pstdev
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_TOKEN_RE = re.compile(r"[A-Za-z']+|[!?]+")

_POSITIVE_LEXICON: dict[str, float] = {
    "great": 0.8, "excellent": 0.9, "awesome": 0.85, "good": 0.55, "happy": 0.75,
    "excited": 0.85, "love": 0.9, "agreed": 0.5, "approve": 0.6, "approved": 0.65,
    "clear": 0.45, "aligned": 0.6, "win": 0.75, "success": 0.85, "successful": 0.85,
    "progress": 0.55, "smooth": 0.55, "solved": 0.75, "fixed": 0.65, "helpful": 0.6,
    "thanks": 0.55, "thank": 0.5, "confident": 0.7, "strong": 0.55, "fast": 0.4,
    "ready": 0.5, "shipped": 0.65, "solid": 0.6, "nice": 0.55, "fantastic": 0.9,
}

_NEGATIVE_LEXICON: dict[str, float] = {
    "bad": -0.7, "worse": -0.8, "worst": -0.95, "problem": -0.65, "issue": -0.5,
    "bug": -0.55, "blocked": -0.8, "blocker": -0.85, "delay": -0.65, "delayed": -0.7,
    "risk": -0.6, "concern": -0.5, "concerned": -0.55, "worried": -0.65, "fail": -0.85,
    "failed": -0.85, "failure": -0.9, "broken": -0.85, "outage": -0.95, "confusing": -0.55,
    "frustrated": -0.8, "slow": -0.45, "missed": -0.65, "error": -0.65, "crash": -0.9,
    "unclear": -0.5, "stuck": -0.7, "hard": -0.3, "late": -0.55, "wrong": -0.65,
}

_NEGATIONS = frozenset({"not", "no", "never", "neither", "barely", "hardly", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "can't", "won't"})
_INTENSIFIERS = {"very": 1.35, "really": 1.3, "extremely": 1.5, "super": 1.4, "totally": 1.3, "absolutely": 1.4, "quite": 1.15}
_DAMPENERS = {"slightly": 0.6, "somewhat": 0.65, "maybe": 0.75, "kind": 0.8}


@dataclass(frozen=True)
class SentimentPoint:
    """Utterance-level sentiment polarity and speaking-energy measurement."""

    index: int
    speaker: str
    start: float
    end: float
    polarity: float
    smoothed_polarity: float
    energy: float
    label: str


@dataclass
class SentimentCurveReport:
    """Aggregated sentiment trajectory and engagement metrics for a meeting."""

    points: list[SentimentPoint] = field(default_factory=list)
    mean_polarity: float = 0.0
    mean_energy: float = 0.0
    volatility: float = 0.0
    speaker_sentiment: dict[str, float] = field(default_factory=dict)
    peak_point: SentimentPoint | None = None
    trough_point: SentimentPoint | None = None


def _label_polarity(score: float) -> str:
    if score >= 0.2:
        return "positive"
    if score <= -0.2:
        return "negative"
    return "neutral"


class SentimentEnergyAnalyzer:
    """Compute utterance sentiment polarity, speaking energy, and smoothed curves."""

    name = "sentiment_energy"
    version = "1.0.0"

    def __init__(self, *, smoothing_window: int = 3, baseline_wpm: float = 140.0) -> None:
        self.smoothing_window = max(1, smoothing_window)
        self.baseline_wpm = max(40.0, baseline_wpm)

    def score_utterance(self, utt: TranscriptUtterance) -> tuple[float, float]:
        """Return `(polarity in [-1, 1], energy in [0, 1])` for a single turn."""
        tokens = _TOKEN_RE.findall(utt.text)
        polarity_sum = 0.0
        lex_hits = 0
        exclamations = 0
        intensifier_hits = 0
        negation_countdown = 0
        modifier = 1.0

        for raw in tokens:
            if "!" in raw:
                exclamations += raw.count("!")
                continue
            if "?" in raw:
                continue
            tok = raw.casefold()
            if tok in _NEGATIONS:
                negation_countdown = 3
                continue
            if tok in _INTENSIFIERS:
                modifier = _INTENSIFIERS[tok]
                intensifier_hits += 1
                continue
            if tok in _DAMPENERS:
                modifier = _DAMPENERS[tok]
                continue

            weight = _POSITIVE_LEXICON.get(tok, _NEGATIVE_LEXICON.get(tok, 0.0))
            if weight != 0.0:
                if negation_countdown > 0:
                    weight = -weight * 0.85
                polarity_sum += weight * modifier
                lex_hits += 1
                modifier = 1.0
            if negation_countdown > 0:
                negation_countdown -= 1

        raw_polarity = polarity_sum / (lex_hits ** 0.5) if lex_hits else 0.0
        polarity = max(-1.0, min(1.0, raw_polarity))

        duration_min = max(utt.duration, 1.0) / 60.0
        wpm = utt.word_count / duration_min
        pace_component = min(1.0, wpm / (self.baseline_wpm * 1.4))
        punctuation_component = min(0.35, exclamations * 0.12)
        emphasis_component = min(0.25, intensifier_hits * 0.08 + abs(polarity) * 0.2)
        energy = max(0.0, min(1.0, 0.55 * pace_component + punctuation_component + emphasis_component))
        return round(polarity, 4), round(energy, 4)

    def _smooth(self, values: Sequence[float]) -> list[float]:
        if not values or self.smoothing_window <= 1:
            return list(values)
        radius = self.smoothing_window // 2
        out: list[float] = []
        for idx in range(len(values)):
            lo = max(0, idx - radius)
            hi = min(len(values), idx + radius + 1)
            out.append(round(sum(values[lo:hi]) / (hi - lo), 4))
        return out

    def analyze_curve(self, utterances: Sequence[TranscriptUtterance]) -> SentimentCurveReport:
        """Build the full sentiment and energy curve across all meeting turns."""
        if not utterances:
            return SentimentCurveReport()

        raw_scores = [self.score_utterance(utt) for utt in utterances]
        raw_polarities = [pair[0] for pair in raw_scores]
        energies = [pair[1] for pair in raw_scores]
        smoothed = self._smooth(raw_polarities)

        points: list[SentimentPoint] = []
        by_speaker: dict[str, list[float]] = {}
        for idx, (utt, pol, sm_pol, eng) in enumerate(zip(utterances, raw_polarities, smoothed, energies)):
            points.append(
                SentimentPoint(
                    index=idx,
                    speaker=utt.speaker,
                    start=utt.start,
                    end=utt.end,
                    polarity=pol,
                    smoothed_polarity=sm_pol,
                    energy=eng,
                    label=_label_polarity(pol),
                )
            )
            by_speaker.setdefault(utt.speaker, []).append(pol)

        speaker_avg = {sp: round(mean(vals), 4) for sp, vals in sorted(by_speaker.items())}
        peak = max(points, key=lambda p: p.polarity)
        trough = min(points, key=lambda p: p.polarity)
        volatility = pstdev(raw_polarities) if len(raw_polarities) > 1 else 0.0

        return SentimentCurveReport(
            points=points,
            mean_polarity=round(mean(raw_polarities), 4),
            mean_energy=round(mean(energies), 4),
            volatility=round(volatility, 4),
            speaker_sentiment=speaker_avg,
            peak_point=peak,
            trough_point=trough,
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run sentiment and energy curve analysis and return standardized results."""
        report = self.analyze_curve(request.utterances)
        findings: list[AnalysisFinding] = []
        for point in report.points:
            if abs(point.polarity) >= 0.45 or point.energy >= 0.78:
                findings.append(
                    AnalysisFinding(
                        kind="sentiment_highlight",
                        text=f"{point.label} shift (polarity={point.polarity:+.2f}, energy={point.energy:.2f})",
                        confidence=round(min(1.0, 0.55 + abs(point.polarity) * 0.4), 4),
                        speaker=point.speaker,
                        start=point.start,
                        end=point.end,
                        attributes={
                            "polarity": point.polarity,
                            "smoothed_polarity": point.smoothed_polarity,
                            "energy": point.energy,
                            "label": point.label,
                        },
                    )
                )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=tuple(findings),
            metrics={
                "mean_polarity": report.mean_polarity,
                "mean_energy": report.mean_energy,
                "volatility": report.volatility,
                "overall_label": _label_polarity(report.mean_polarity),
            },
            summary=(
                f"Overall sentiment: {_label_polarity(report.mean_polarity)} "
                f"(mean={report.mean_polarity:+.2f}, energy={report.mean_energy:.2f})."
            ),
        )
