"""Transcript diffing, inline revision markup, and edit-distance tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher, unified_diff
from enum import Enum
from typing import Sequence


class DiffOp(str, Enum):
    """Token-level diff operation category."""

    EQUAL = "equal"
    INSERT = "insert"
    DELETE = "delete"
    REPLACE = "replace"


@dataclass(frozen=True)
class TokenEdit:
    """Single contiguous token difference between original and revised text."""

    op: DiffOp
    original_tokens: tuple[str, ...]
    revised_tokens: tuple[str, ...]
    orig_start: int
    orig_end: int
    rev_start: int
    rev_end: int

    @property
    def distance(self) -> int:
        """Edit distance contribution of this operation."""
        if self.op == DiffOp.EQUAL:
            return 0
        return max(len(self.original_tokens), len(self.revised_tokens))


@dataclass(frozen=True)
class SegmentDiff:
    """Diff statistics and token edits for a single transcript segment."""

    segment_id: str
    edits: tuple[TokenEdit, ...]
    edit_distance: int
    similarity: float
    original_word_count: int
    revised_word_count: int

    @property
    def modified(self) -> bool:
        """Return True if any non-equal operation was detected."""
        return self.edit_distance > 0

    def render_inline(self) -> str:
        """Render diff inline using `[-deleted-]` and `{+inserted+}` markers."""
        parts: list[str] = []
        for edit in self.edits:
            if edit.op == DiffOp.EQUAL:
                parts.append(" ".join(edit.original_tokens))
            elif edit.op == DiffOp.DELETE:
                parts.append(f"[-{' '.join(edit.original_tokens)}-]")
            elif edit.op == DiffOp.INSERT:
                parts.append(f"{{+{' '.join(edit.revised_tokens)}+}}")
            else:
                parts.append(
                    f"[-{' '.join(edit.original_tokens)}-]{{+{' '.join(edit.revised_tokens)}+}}"
                )
        return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class RevisionRecord:
    """Audit entry capturing a transcript edit event and its edit distance."""

    revision_id: int
    author: str
    timestamp: str
    segment_id: str
    edit_distance: int
    similarity: float
    note: str = ""


@dataclass
class TranscriptDiffReport:
    """Aggregate diff comparison across all segments of a transcript."""

    segment_diffs: list[SegmentDiff] = field(default_factory=list)
    total_edit_distance: int = 0
    total_original_words: int = 0
    total_revised_words: int = 0
    changed_segments: int = 0

    @property
    def normalized_edit_rate(self) -> float:
        """Edit distance normalized by total original word count."""
        denom = max(1, self.total_original_words)
        return round(self.total_edit_distance / denom, 4)

    @property
    def retention_rate(self) -> float:
        """Approximate fraction of words preserved unchanged."""
        return round(max(0.0, 1.0 - self.normalized_edit_rate), 4)


class TranscriptDiffTracker:
    """Compute transcript diffs and maintain a chronological revision ledger."""

    def __init__(self, *, case_sensitive: bool = True) -> None:
        self.case_sensitive = case_sensitive
        self._history: list[RevisionRecord] = []

    @property
    def history(self) -> list[RevisionRecord]:
        """Return a copy of recorded revision history entries."""
        return list(self._history)

    def _norm(self, tokens: Sequence[str]) -> list[str]:
        return list(tokens) if self.case_sensitive else [t.casefold() for t in tokens]

    def diff_segment(
        self,
        original: str,
        revised: str,
        *,
        segment_id: str = "seg-0",
    ) -> SegmentDiff:
        """Compute token-level edits and similarity between two text versions."""
        orig_tokens = original.split()
        rev_tokens = revised.split()
        matcher = SequenceMatcher(
            a=self._norm(orig_tokens),
            b=self._norm(rev_tokens),
            autojunk=False,
        )

        edits: list[TokenEdit] = []
        edit_distance = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            op = DiffOp(tag)
            token_edit = TokenEdit(
                op=op,
                original_tokens=tuple(orig_tokens[i1:i2]),
                revised_tokens=tuple(rev_tokens[j1:j2]),
                orig_start=i1,
                orig_end=i2,
                rev_start=j1,
                rev_end=j2,
            )
            edits.append(token_edit)
            edit_distance += token_edit.distance

        return SegmentDiff(
            segment_id=segment_id,
            edits=tuple(edits),
            edit_distance=edit_distance,
            similarity=round(matcher.ratio(), 4),
            original_word_count=len(orig_tokens),
            revised_word_count=len(rev_tokens),
        )

    def diff_transcripts(
        self,
        original_segments: Sequence[tuple[str, str]],
        revised_segments: Sequence[tuple[str, str]],
    ) -> TranscriptDiffReport:
        """Compare paired `(segment_id, text)` sequences across an entire transcript."""
        rev_map = dict(revised_segments)
        orig_ids = [sid for sid, _ in original_segments]
        all_ids = list(orig_ids) + [sid for sid, _ in revised_segments if sid not in set(orig_ids)]
        orig_map = dict(original_segments)

        diffs: list[SegmentDiff] = []
        total_dist = 0
        total_orig = 0
        total_rev = 0
        changed = 0

        for seg_id in all_ids:
            seg_diff = self.diff_segment(
                orig_map.get(seg_id, ""),
                rev_map.get(seg_id, ""),
                segment_id=seg_id,
            )
            diffs.append(seg_diff)
            total_dist += seg_diff.edit_distance
            total_orig += seg_diff.original_word_count
            total_rev += seg_diff.revised_word_count
            if seg_diff.modified:
                changed += 1

        return TranscriptDiffReport(
            segment_diffs=diffs,
            total_edit_distance=total_dist,
            total_original_words=total_orig,
            total_revised_words=total_rev,
            changed_segments=changed,
        )

    def record_revision(
        self,
        segment_id: str,
        original: str,
        revised: str,
        *,
        author: str,
        note: str = "",
        timestamp: str | None = None,
    ) -> RevisionRecord:
        """Diff an edit and append an immutable audit record to the revision ledger."""
        diff = self.diff_segment(original, revised, segment_id=segment_id)
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        record = RevisionRecord(
            revision_id=len(self._history) + 1,
            author=author,
            timestamp=ts,
            segment_id=segment_id,
            edit_distance=diff.edit_distance,
            similarity=diff.similarity,
            note=note,
        )
        self._history.append(record)
        return record

    def author_summary(self) -> dict[str, dict[str, int | float]]:
        """Summarize edit count and cumulative edit distance per editor."""
        buckets: dict[str, list[RevisionRecord]] = {}
        for rec in self._history:
            buckets.setdefault(rec.author, []).append(rec)
        return {
            author: {
                "revisions": len(items),
                "total_edit_distance": sum(i.edit_distance for i in items),
                "avg_similarity": round(sum(i.similarity for i in items) / len(items), 4),
            }
            for author, items in sorted(buckets.items())
        }

    def unified_patch(
        self,
        original: str,
        revised: str,
        *,
        from_label: str = "original.txt",
        to_label: str = "revised.txt",
    ) -> str:
        """Render a standard unified diff patch for multi-line transcript text."""
        diff_lines = unified_diff(
            original.splitlines(keepends=True),
            revised.splitlines(keepends=True),
            fromfile=from_label,
            tofile=to_label,
        )
        return "".join(diff_lines)
