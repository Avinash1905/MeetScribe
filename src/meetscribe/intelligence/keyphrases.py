"""Keyphrase ranking and TF-IDF glossary extraction for meeting transcripts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")
_ACRONYM_PAREN_RE = re.compile(r"\b([A-Z]{2,6})\s*\(([A-Za-z][A-Za-z\s\-]{4,60})\)")
_EXPANDED_PAREN_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,5})\s*\(([A-Z]{2,6})\)")
_DEFINE_RE = re.compile(r"(?i)\b([A-Za-z][A-Za-z0-9\-]{1,24})\s+(?:stands for|means|refers to)\s+([^.?!]{6,80})")

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "been", "will", "would", "could", "should", "about", "there", "their", "they",
    "them", "then", "than", "when", "what", "which", "where", "who", "how", "why",
    "not", "but", "you", "your", "our", "out", "can", "all", "one", "two", "just",
    "like", "into", "over", "also", "more", "some", "very", "yeah", "okay", "right",
    "well", "think", "going", "know", "really", "actually", "maybe", "here", "does",
    "did", "has", "had", "got", "get", "let", "lets", "make", "need", "want", "good",
})


@dataclass(frozen=True)
class Keyphrase:
    """Ranked candidate keyphrase extracted from a transcript."""

    phrase: str
    score: float
    frequency: int
    document_frequency: int
    ngram_size: int
    first_timestamp: float


@dataclass(frozen=True)
class GlossaryEntry:
    """Term or acronym paired with its extracted definition and occurrence count."""

    term: str
    definition: str
    occurrences: int
    source: str


@dataclass
class KeyphraseGlossaryOutput:
    """Combined keyphrase rankings and domain glossary entries."""

    keyphrases: list[Keyphrase] = field(default_factory=list)
    glossary: list[GlossaryEntry] = field(default_factory=list)


def _tokenize_keep_case(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _candidate_ngrams(tokens: Sequence[str], max_n: int) -> list[str]:
    ngrams: list[str] = []
    lowered = [t.casefold() for t in tokens]
    length = len(tokens)
    for n in range(1, max_n + 1):
        for i in range(length - n + 1):
            window = lowered[i : i + n]
            if window[0] in _STOPWORDS or window[-1] in _STOPWORDS:
                continue
            if all(w in _STOPWORDS or len(w) < 3 for w in window):
                continue
            ngrams.append(" ".join(window))
    return ngrams


class KeyphraseGlossaryExtractor:
    """Extract TF-IDF ranked keyphrases and inline acronym/term glossary entries."""

    name = "keyphrase_glossary"
    version = "1.0.0"

    def __init__(
        self,
        *,
        top_k: int = 15,
        max_ngram: int = 3,
        min_frequency: int = 1,
        prune_subphrases: bool = True,
    ) -> None:
        self.top_k = max(1, top_k)
        self.max_ngram = max(1, min(4, max_ngram))
        self.min_frequency = max(1, min_frequency)
        self.prune_subphrases = prune_subphrases

    def _extract_glossary(self, utterances: Sequence[TranscriptUtterance]) -> list[GlossaryEntry]:
        full_text = " ".join(u.text for u in utterances)
        definitions: dict[str, tuple[str, str]] = {}

        for match in _ACRONYM_PAREN_RE.finditer(full_text):
            acronym, expansion = match.group(1), match.group(2).strip()
            definitions.setdefault(acronym, (expansion, "acronym_paren"))
        for match in _EXPANDED_PAREN_RE.finditer(full_text):
            expansion, acronym = match.group(1).strip(), match.group(2)
            definitions.setdefault(acronym, (expansion, "expanded_paren"))
        for match in _DEFINE_RE.finditer(full_text):
            term, meaning = match.group(1).strip(), match.group(2).strip(" ,;:")
            if term.casefold() not in _STOPWORDS and len(meaning.split()) >= 2:
                definitions.setdefault(term, (meaning, "explicit_definition"))

        lower_corpus = full_text.casefold()
        entries: list[GlossaryEntry] = []
        for term, (definition, source) in sorted(definitions.items()):
            occ = len(re.findall(rf"\b{re.escape(term.casefold())}\b", lower_corpus))
            entries.append(GlossaryEntry(term=term, definition=definition, occurrences=max(1, occ), source=source))
        entries.sort(key=lambda e: (-e.occurrences, e.term))
        return entries

    def extract(self, utterances: Sequence[TranscriptUtterance]) -> KeyphraseGlossaryOutput:
        """Rank keyphrases via TF-IDF and mine inline glossary definitions."""
        if not utterances:
            return KeyphraseGlossaryOutput()

        tf_total: Counter[str] = Counter()
        doc_freq: Counter[str] = Counter()
        first_seen: dict[str, float] = {}
        capitalized_bonus: Counter[str] = Counter()

        for idx, utt in enumerate(utterances):
            raw_tokens = _tokenize_keep_case(utt.text)
            for tok in raw_tokens:
                if tok[0].isupper() and len(tok) > 1:
                    capitalized_bonus[tok.casefold()] += 1
            ngrams = _candidate_ngrams(raw_tokens, self.max_ngram)
            tf_total.update(ngrams)
            for phrase in set(ngrams):
                doc_freq[phrase] += 1
                first_seen.setdefault(phrase, utt.start)

        n_docs = len(utterances)
        candidates: list[Keyphrase] = []
        for phrase, tf in tf_total.items():
            if tf < self.min_frequency:
                continue
            df = doc_freq[phrase]
            idf = math.log((n_docs + 1) / (df + 1)) + 1.0
            words = phrase.split()
            ngram_boost = 1.0 + 0.18 * (len(words) - 1)
            cap_hits = sum(1 for w in words if capitalized_bonus.get(w, 0) >= 1)
            cap_boost = 1.0 + 0.08 * cap_hits
            first_ts = first_seen[phrase]
            score = (1.0 + math.log(tf)) * idf * ngram_boost * cap_boost
            candidates.append(
                Keyphrase(
                    phrase=phrase,
                    score=round(score, 4),
                    frequency=tf,
                    document_frequency=df,
                    ngram_size=len(words),
                    first_timestamp=first_ts,
                )
            )

        candidates.sort(key=lambda kp: (-kp.score, -kp.frequency, kp.phrase))

        selected: list[Keyphrase] = []
        for cand in candidates:
            if len(selected) >= self.top_k:
                break
            if self.prune_subphrases and any(
                cand.phrase in existing.phrase and cand.frequency <= existing.frequency
                for existing in selected
            ):
                continue
            selected.append(cand)

        glossary = self._extract_glossary(utterances)
        return KeyphraseGlossaryOutput(keyphrases=selected, glossary=glossary)

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Extract keyphrases and glossary terms as standardized findings."""
        output = self.extract(request.utterances)
        findings: list[AnalysisFinding] = []
        max_score = max((k.score for k in output.keyphrases), default=1.0)
        for kp in output.keyphrases:
            findings.append(
                AnalysisFinding(
                    kind="keyphrase",
                    text=kp.phrase,
                    confidence=round(min(1.0, kp.score / max_score), 4),
                    start=kp.first_timestamp,
                    attributes={
                        "score": kp.score,
                        "frequency": kp.frequency,
                        "ngram_size": kp.ngram_size,
                    },
                )
            )
        for entry in output.glossary:
            findings.append(
                AnalysisFinding(
                    kind="glossary_entry",
                    text=f"{entry.term}: {entry.definition}",
                    confidence=0.9 if entry.source != "explicit_definition" else 0.78,
                    attributes={"term": entry.term, "occurrences": entry.occurrences, "source": entry.source},
                )
            )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=tuple(findings),
            metrics={
                "keyphrase_count": len(output.keyphrases),
                "glossary_count": len(output.glossary),
            },
            summary=", ".join(kp.phrase for kp in output.keyphrases[:8]),
        )
