"""Custom domain glossary replacer for correcting ASR terminology errors."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from meetscribe.core.exceptions import ValidationError
from meetscribe.core.models import TranscriptSegment


@dataclass(frozen=True, slots=True)
class GlossaryTerm:
    """Canonical domain term paired with recognized ASR misspellings or aliases."""

    canonical: str
    aliases: tuple[str, ...]
    case_sensitive: bool = False
    whole_word: bool = True
    category: str | None = None

    def __post_init__(self) -> None:
        if not self.canonical.strip():
            raise ValidationError("GlossaryTerm canonical value must be non-empty")
        if not self.aliases:
            raise ValidationError(f"GlossaryTerm '{self.canonical}' requires at least one alias")


@dataclass(frozen=True, slots=True)
class ReplacementReport:
    """Summary of glossary substitutions performed on text or segments."""

    total_replacements: int
    counts_by_term: dict[str, int]

    def to_dict(self) -> dict[str, int | dict[str, int]]:
        """Serialize replacement counts into a dictionary."""
        return {
            "total_replacements": self.total_replacements,
            "counts_by_term": dict(self.counts_by_term),
        }


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    term: GlossaryTerm
    pattern: re.Pattern[str]


def _compile_alias(alias: str, *, case_sensitive: bool, whole_word: bool) -> re.Pattern[str]:
    escaped = re.escape(alias.strip()).replace(r"\ ", r"\s+")
    expr = rf"\b{escaped}\b" if whole_word else escaped
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(expr, flags)


class DomainGlossary:
    """Compile and apply ordered domain-term replacements across transcripts."""

    def __init__(self, terms: Iterable[GlossaryTerm] = ()) -> None:
        self._terms: list[GlossaryTerm] = []
        self._rules: list[_CompiledRule] = []
        for term in terms:
            self.add_term(term)

    def add_term(self, term: GlossaryTerm) -> None:
        """Add a :class:`GlossaryTerm` and compile longest-first alias rules."""
        self._terms.append(term)
        for alias in term.aliases:
            if not alias.strip():
                continue
            self._rules.append(
                _CompiledRule(
                    term=term,
                    pattern=_compile_alias(
                        alias,
                        case_sensitive=term.case_sensitive,
                        whole_word=term.whole_word,
                    ),
                )
            )
        self._rules.sort(key=lambda rule: len(rule.pattern.pattern), reverse=True)

    @property
    def terms(self) -> tuple[GlossaryTerm, ...]:
        """Return immutable snapshot of registered glossary terms."""
        return tuple(self._terms)

    def apply(self, text: str) -> tuple[str, ReplacementReport]:
        """Replace known domain aliases in ``text`` and return ``(updated_text, report)``."""
        if not text or not self._rules:
            return text, ReplacementReport(total_replacements=0, counts_by_term={})

        working = text
        counts: Counter[str] = Counter()
        for rule in self._rules:
            def _sub(match: re.Match[str], canonical: str = rule.term.canonical) -> str:
                if match.group(0) == canonical:
                    return canonical
                counts[canonical] += 1
                return canonical

            working = rule.pattern.sub(_sub, working)

        return working, ReplacementReport(
            total_replacements=sum(counts.values()),
            counts_by_term=dict(sorted(counts.items())),
        )

    def apply_segments(
        self,
        segments: Sequence[TranscriptSegment],
    ) -> tuple[list[TranscriptSegment], ReplacementReport]:
        """Apply glossary replacements across a sequence of transcript segments."""
        updated: list[TranscriptSegment] = []
        total_counts: Counter[str] = Counter()
        for seg in segments:
            new_text, report = self.apply(seg.text)
            total_counts.update(report.counts_by_term)
            updated.append(seg.with_text(new_text) if new_text != seg.text else seg)
        return updated, ReplacementReport(
            total_replacements=sum(total_counts.values()),
            counts_by_term=dict(sorted(total_counts.items())),
        )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str | Sequence[str]]) -> DomainGlossary:
        """Build a glossary from ``{canonical: alias_or_aliases}``."""
        terms: list[GlossaryTerm] = []
        for canonical, raw_aliases in mapping.items():
            if isinstance(raw_aliases, str):
                aliases = (raw_aliases,)
            else:
                aliases = tuple(str(item) for item in raw_aliases if str(item).strip())
            if aliases:
                terms.append(GlossaryTerm(canonical=canonical, aliases=aliases))
        return cls(terms)

    @classmethod
    def from_json_file(cls, path: str | Path) -> DomainGlossary:
        """Load glossary terms from a JSON object or list of term objects."""
        target = Path(path)
        payload = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return cls.from_mapping(payload)
        if isinstance(payload, list):
            terms: list[GlossaryTerm] = []
            for item in payload:
                if not isinstance(item, dict) or "canonical" not in item:
                    raise ValidationError(f"Invalid glossary entry in {target}: {item!r}")
                raw_aliases = item.get("aliases") or ()
                terms.append(
                    GlossaryTerm(
                        canonical=str(item["canonical"]),
                        aliases=tuple(str(a) for a in raw_aliases),
                        case_sensitive=bool(item.get("case_sensitive", False)),
                        whole_word=bool(item.get("whole_word", True)),
                        category=item.get("category"),
                    )
                )
            return cls(terms)
        raise ValidationError(f"Unsupported JSON glossary root type in {target}")

    @classmethod
    def from_csv_file(cls, path: str | Path) -> DomainGlossary:
        """Load glossary entries from a CSV file with ``canonical,aliases`` columns."""
        target = Path(path)
        terms: list[GlossaryTerm] = []
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                canonical = (row.get("canonical") or "").strip()
                aliases_raw = row.get("aliases") or ""
                aliases = tuple(a.strip() for a in aliases_raw.split("|") if a.strip())
                if not canonical or not aliases:
                    continue
                terms.append(
                    GlossaryTerm(
                        canonical=canonical,
                        aliases=aliases,
                        case_sensitive=(row.get("case_sensitive") or "").strip().lower() == "true",
                        whole_word=(row.get("whole_word") or "true").strip().lower() != "false",
                        category=(row.get("category") or "").strip() or None,
                    )
                )
        return cls(terms)
