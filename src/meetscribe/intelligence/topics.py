"""Topic segmentation for meeting transcripts using the TextTiling algorithm."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from statistics import mean, pstdev
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "been", "will", "would", "could", "should", "about", "there", "their", "they",
    "them", "then", "than", "when", "what", "which", "where", "who", "how", "why",
    "not", "but", "you", "your", "our", "out", "can", "all", "one", "two", "just",
    "like", "into", "over", "also", "more", "some", "very", "yeah", "okay", "right",
    "well", "think", "going", "know", "really", "actually", "maybe", "here", "does",
})


def _tokenize(text: str) -> list[str]:
    return [tok.casefold() for tok in _TOKEN_RE.findall(text) if tok.casefold() not in _STOPWORDS]


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    common = set(left.keys()) & set(right.keys())
    if not common:
        return 0.0
    dot = sum(left[k] * right[k] for k in common)
    norm_l = math.sqrt(sum(v * v for v in left.values()))
    norm_r = math.sqrt(sum(v * v for v in right.values()))
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return dot / (norm_l * norm_r)


def _smooth(values: Sequence[float], window: int) -> list[float]:
    if not values or window <= 1:
        return list(values)
    radius = max(1, window // 2)
    smoothed: list[float] = []
    for idx in range(len(values)):
        lo = max(0, idx - radius)
        hi = min(len(values), idx + radius + 1)
        smoothed.append(sum(values[lo:hi]) / (hi - lo))
    return smoothed


def _depth_scores(scores: Sequence[float]) -> list[float]:
    """Compute TextTiling depth score for each gap in the smoothed cohesion curve."""
    depths: list[float] = []
    n = len(scores)
    for idx in range(n):
        left_peak = scores[idx]
        for j in range(idx - 1, -1, -1):
            if scores[j] >= left_peak:
                left_peak = scores[j]
            else:
                break
        right_peak = scores[idx]
        for j in range(idx + 1, n):
            if scores[j] >= right_peak:
                right_peak = scores[j]
            else:
                break
        depths.append((left_peak - scores[idx]) + (right_peak - scores[idx]))
    return depths


@dataclass(frozen=True)
class TopicSegment:
    """Contiguous range of utterances belonging to a single discovered topic."""

    topic_index: int
    start_utterance: int
    end_utterance: int
    start_time: float
    end_time: float
    keywords: tuple[str, ...]
    speakers: tuple[str, ...]
    utterance_count: int
    cohesion_score: float


@dataclass
class TopicSegmentationResult:
    """Full TextTiling segmentation output with gap similarity and depth diagnostics."""

    topics: list[TopicSegment] = field(default_factory=list)
    gap_similarities: list[float] = field(default_factory=list)
    depth_scores: list[float] = field(default_factory=list)
    threshold: float = 0.0


class TextTilingSegmenter:
    """Detect topic shifts in meeting transcripts via TextTiling lexical cohesion."""

    name = "texttiling_topics"
    version = "1.0.0"

    def __init__(
        self,
        *,
        block_size: int = 3,
        smoothing_window: int = 3,
        depth_std_multiplier: float = 0.75,
        min_topic_utterances: int = 2,
        top_keywords: int = 5,
    ) -> None:
        if block_size < 1:
            raise ValueError("block_size must be >= 1.")
        if min_topic_utterances < 1:
            raise ValueError("min_topic_utterances must be >= 1.")
        self.block_size = block_size
        self.smoothing_window = smoothing_window
        self.depth_std_multiplier = depth_std_multiplier
        self.min_topic_utterances = min_topic_utterances
        self.top_keywords = top_keywords

    def segment(self, utterances: Sequence[TranscriptUtterance]) -> TopicSegmentationResult:
        """Partition `utterances` into lexically coherent topic segments."""
        n = len(utterances)
        if n == 0:
            return TopicSegmentationResult()
        if n < max(2, self.min_topic_utterances * 2):
            topic = self._build_topic(0, 0, n, utterances, 1.0)
            return TopicSegmentationResult(topics=[topic])

        counters = [Counter(_tokenize(u.text)) for u in utterances]
        gap_count = n - 1
        raw_sims: list[float] = []

        for gap in range(gap_count):
            left_start = max(0, gap + 1 - self.block_size)
            right_end = min(n, gap + 1 + self.block_size)
            left_vec: Counter[str] = Counter()
            right_vec: Counter[str] = Counter()
            for idx in range(left_start, gap + 1):
                left_vec.update(counters[idx])
            for idx in range(gap + 1, right_end):
                right_vec.update(counters[idx])
            raw_sims.append(_cosine(left_vec, right_vec))

        smoothed = _smooth(raw_sims, self.smoothing_window)
        depths = _depth_scores(smoothed)
        avg_depth = mean(depths) if depths else 0.0
        std_depth = pstdev(depths) if len(depths) > 1 else 0.0
        threshold = avg_depth + self.depth_std_multiplier * std_depth

        boundaries: list[int] = []
        last_boundary = 0
        for gap_idx, depth in enumerate(depths):
            is_local_max = (
                (gap_idx == 0 or depth >= depths[gap_idx - 1])
                and (gap_idx == len(depths) - 1 or depth >= depths[gap_idx + 1])
            )
            split_pos = gap_idx + 1
            if (
                depth > threshold
                and depth > 0.05
                and is_local_max
                and split_pos - last_boundary >= self.min_topic_utterances
                and n - split_pos >= self.min_topic_utterances
            ):
                boundaries.append(split_pos)
                last_boundary = split_pos

        ranges: list[tuple[int, int]] = []
        start = 0
        for split in boundaries:
            ranges.append((start, split))
            start = split
        ranges.append((start, n))

        topics: list[TopicSegment] = []
        for idx, (lo, hi) in enumerate(ranges):
            internal = smoothed[lo : hi - 1] if hi - lo > 1 else [1.0]
            cohesion = sum(internal) / len(internal) if internal else 1.0
            topics.append(self._build_topic(idx, lo, hi, utterances, cohesion))

        return TopicSegmentationResult(
            topics=topics,
            gap_similarities=[round(s, 4) for s in smoothed],
            depth_scores=[round(d, 4) for d in depths],
            threshold=round(threshold, 4),
        )

    def _build_topic(
        self,
        topic_index: int,
        lo: int,
        hi: int,
        utterances: Sequence[TranscriptUtterance],
        cohesion: float,
    ) -> TopicSegment:
        window = utterances[lo:hi]
        freq: Counter[str] = Counter()
        speakers: dict[str, None] = {}
        for utt in window:
            freq.update(_tokenize(utt.text))
            speakers.setdefault(utt.speaker, None)
        keywords = tuple(word for word, _ in freq.most_common(self.top_keywords))
        return TopicSegment(
            topic_index=topic_index,
            start_utterance=lo,
            end_utterance=hi - 1,
            start_time=window[0].start,
            end_time=window[-1].end,
            keywords=keywords,
            speakers=tuple(speakers.keys()),
            utterance_count=len(window),
            cohesion_score=round(cohesion, 4),
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run TextTiling segmentation and return standardized analyzer findings."""
        seg_result = self.segment(request.utterances)
        findings = tuple(
            AnalysisFinding(
                kind="topic_segment",
                text=", ".join(topic.keywords) or f"Topic {topic.topic_index + 1}",
                confidence=min(1.0, max(0.3, topic.cohesion_score)),
                start=topic.start_time,
                end=topic.end_time,
                attributes={
                    "topic_index": topic.topic_index,
                    "keywords": list(topic.keywords),
                    "speakers": list(topic.speakers),
                    "utterance_count": topic.utterance_count,
                },
            )
            for topic in seg_result.topics
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "topic_count": len(seg_result.topics),
                "depth_threshold": seg_result.threshold,
            },
            summary=f"Detected {len(seg_result.topics)} topic segment(s).",
        )
