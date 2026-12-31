"""WER, CER, MER, WIL, and WIP accuracy metrics for transcript evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import mean
from typing import Mapping, Sequence


_PUNCT_RE = re.compile(r"[^\w\s']+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class EditCounts:
    """Minimum-edit operation counts between a reference and hypothesis sequence."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def reference_length(self) -> int:
        """Total token count in the reference sequence (`H + S + D`)."""
        return self.hits + self.substitutions + self.deletions

    @property
    def hypothesis_length(self) -> int:
        """Total token count in the hypothesis sequence (`H + S + I`)."""
        return self.hits + self.substitutions + self.insertions

    @property
    def total_edits(self) -> int:
        """Sum of substitutions, deletions, and insertions."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        """Return `(S + D + I) / max(1, N)`."""
        if self.reference_length == 0:
            return 0.0 if self.insertions == 0 else 1.0
        return self.total_edits / self.reference_length


@dataclass(frozen=True)
class AccuracyResult:
    """Single-utterance transcription accuracy metrics."""

    wer: float
    cer: float
    mer: float
    wil: float
    wip: float
    word_edits: EditCounts
    char_edits: EditCounts


@dataclass
class CorpusAccuracyReport:
    """Aggregated accuracy metrics across a dataset of utterances."""

    micro_wer: float
    macro_wer: float
    micro_cer: float
    macro_cer: float
    total_word_edits: EditCounts
    total_char_edits: EditCounts
    utterance_count: int
    by_speaker: dict[str, float] = field(default_factory=dict)


def _levenshtein_counts(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Compute optimal edit counts `(H, S, D, I)` via dynamic programming."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return EditCounts(0, 0, 0, m)
    if m == 0:
        return EditCounts(0, 0, n, 0)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0=hit, 1=sub, 2=del, 3=ins

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = 3

    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        back_row = back[i]
        for j in range(1, m + 1):
            cost_sub = prev_row[j - 1] + (0 if ri == hyp[j - 1] else 1)
            cost_del = prev_row[j] + 1
            cost_ins = row[j - 1] + 1
            best = cost_sub
            op = 0 if ri == hyp[j - 1] else 1
            if cost_del < best:
                best = cost_del
                op = 2
            if cost_ins < best:
                best = cost_ins
                op = 3
            row[j] = best
            back_row[j] = op

    hits = subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 0:
            hits += 1
            i -= 1
            j -= 1
        elif op == 1:
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditCounts(hits, subs, dels, ins)


class TranscriptMetrics:
    """Compute word- and character-level accuracy metrics against references."""

    def __init__(
        self,
        *,
        lowercase: bool = True,
        strip_punctuation: bool = True,
        strip_fillers: bool = False,
        fillers: Sequence[str] = ("um", "uh", "er", "ah", "hmm"),
    ) -> None:
        self.lowercase = lowercase
        self.strip_punctuation = strip_punctuation
        self.strip_fillers = strip_fillers
        self._filler_set = {f.casefold() for f in fillers}

    def normalize(self, text: str) -> str:
        """Apply configured normalization prior to error-rate computation."""
        result = text
        if self.lowercase:
            result = result.casefold()
        if self.strip_punctuation:
            result = _PUNCT_RE.sub(" ", result)
        tokens = _SPACE_RE.sub(" ", result).strip().split()
        if self.strip_fillers:
            tokens = [tok for tok in tokens if tok.casefold() not in self._filler_set]
        return " ".join(tokens)

    def evaluate(self, reference: str, hypothesis: str) -> AccuracyResult:
        """Evaluate WER, CER, MER, WIL, and WIP for a single transcript pair."""
        norm_ref = self.normalize(reference)
        norm_hyp = self.normalize(hypothesis)

        ref_words = norm_ref.split()
        hyp_words = norm_hyp.split()
        word_edits = _levenshtein_counts(ref_words, hyp_words)

        ref_chars = list(norm_ref.replace(" ", ""))
        hyp_chars = list(norm_hyp.replace(" ", ""))
        char_edits = _levenshtein_counts(ref_chars, hyp_chars)

        denom_mer = word_edits.hits + word_edits.substitutions + word_edits.deletions + word_edits.insertions
        mer = 0.0 if denom_mer == 0 else word_edits.total_edits / denom_mer

        ref_len = word_edits.reference_length
        hyp_len = word_edits.hypothesis_length
        if ref_len == 0 and hyp_len == 0:
            wip = 1.0
        elif ref_len == 0 or hyp_len == 0:
            wip = 0.0
        else:
            wip = (word_edits.hits / ref_len) * (word_edits.hits / hyp_len)
        wil = 1.0 - wip

        return AccuracyResult(
            wer=round(word_edits.error_rate, 4),
            cer=round(char_edits.error_rate, 4),
            mer=round(mer, 4),
            wil=round(wil, 4),
            wip=round(wip, 4),
            word_edits=word_edits,
            char_edits=char_edits,
        )

    def evaluate_corpus(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        speakers: Sequence[str] | None = None,
    ) -> CorpusAccuracyReport:
        """Evaluate corpus-level micro/macro WER & CER with optional speaker breakdown."""
        if not pairs:
            empty = EditCounts(0, 0, 0, 0)
            return CorpusAccuracyReport(0.0, 0.0, 0.0, 0.0, empty, empty, 0)

        results = [self.evaluate(ref, hyp) for ref, hyp in pairs]
        total_w = EditCounts(
            sum(r.word_edits.hits for r in results),
            sum(r.word_edits.substitutions for r in results),
            sum(r.word_edits.deletions for r in results),
            sum(r.word_edits.insertions for r in results),
        )
        total_c = EditCounts(
            sum(r.char_edits.hits for r in results),
            sum(r.char_edits.substitutions for r in results),
            sum(r.char_edits.deletions for r in results),
            sum(r.char_edits.insertions for r in results),
        )

        by_speaker: dict[str, float] = {}
        if speakers is not None:
            grouped: dict[str, list[AccuracyResult]] = {}
            for sp, res in zip(speakers, results):
                grouped.setdefault(sp, []).append(res)
            for sp, items in sorted(grouped.items()):
                edits = sum(r.word_edits.total_edits for r in items)
                ref_len = sum(r.word_edits.reference_length for r in items)
                by_speaker[sp] = round(0.0 if ref_len == 0 else edits / ref_len, 4)

        return CorpusAccuracyReport(
            micro_wer=round(total_w.error_rate, 4),
            macro_wer=round(mean(r.wer for r in results), 4),
            micro_cer=round(total_c.error_rate, 4),
            macro_cer=round(mean(r.cer for r in results), 4),
            total_word_edits=total_w,
            total_char_edits=total_c,
            utterance_count=len(results),
            by_speaker=by_speaker,
        )

    def compare_systems(
        self,
        references: Sequence[str],
        systems: Mapping[str, Sequence[str]],
    ) -> dict[str, CorpusAccuracyReport]:
        """Benchmark multiple ASR hypothesis sets against the same reference corpus."""
        return {
            name: self.evaluate_corpus(list(zip(references, hyps)))
            for name, hyps in systems.items()
        }
