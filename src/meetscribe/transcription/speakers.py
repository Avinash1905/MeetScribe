"""Speaker-label normalization and alias-map management for transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import get_close_matches
import json
import re
from typing import Any, Iterable, Mapping, Sequence


_GENERIC_SPEAKER_RE = re.compile(
    r"^(?:speaker|spk|spk_|s|voice|participant|ch|channel)[_\s\-#:]*0*(\d+)$",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TRIM_RE = re.compile(r"^[\[\]()<>\"'`:\-–—]+|[\[\]()<>\"'`:\-–—]+$")


def _normalize_key(label: str) -> str:
    """Return a canonical lookup key for case- and punctuation-insensitive matching."""
    cleaned = _PUNCT_TRIM_RE.sub("", label.strip())
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.casefold()


@dataclass(frozen=True)
class SpeakerProfile:
    """Canonical identity record for a meeting participant."""

    speaker_id: str
    display_name: str
    role: str | None = None
    email: str | None = None
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this profile to a plain dictionary."""
        return {
            "speaker_id": self.speaker_id,
            "display_name": self.display_name,
            "role": self.role,
            "email": self.email,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True)
class SpeakerAliasRule:
    """Regex-based rule mapping matching raw speaker labels to a canonical name."""

    pattern: str
    canonical_name: str
    priority: int = 0
    ignore_case: bool = True

    def compile(self) -> re.Pattern[str]:
        """Compile the rule regex with configured flags."""
        flags = re.IGNORECASE if self.ignore_case else 0
        return re.compile(self.pattern, flags)


@dataclass(frozen=True)
class NormalizationEvent:
    """Audit record describing how a raw speaker label was resolved."""

    raw_label: str
    canonical_name: str
    strategy: str
    confidence: float


@dataclass
class SpeakerNormalizationReport:
    """Summary of speaker normalization applied across a sequence of turns."""

    normalized_labels: list[str]
    events: list[NormalizationEvent] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    unresolved: set[str] = field(default_factory=set)

    @property
    def unique_speakers(self) -> list[str]:
        """Return unique canonical speakers ordered by descending turn count."""
        return [
            name
            for name, _ in sorted(
                self.counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ]


class SpeakerNormalizer:
    """Resolve noisy diarization labels and participant aliases to canonical names."""

    def __init__(
        self,
        alias_map: Mapping[str, str] | None = None,
        profiles: Iterable[SpeakerProfile] = (),
        rules: Iterable[SpeakerAliasRule] = (),
        *,
        fuzzy_cutoff: float = 0.84,
        one_based_generic: bool = True,
        generic_prefix: str = "Speaker",
        unknown_label: str = "Unknown Speaker",
    ) -> None:
        self.fuzzy_cutoff = fuzzy_cutoff
        self.one_based_generic = one_based_generic
        self.generic_prefix = generic_prefix.strip() or "Speaker"
        self.unknown_label = unknown_label
        self._aliases: dict[str, str] = {}
        self._canonical_keys: dict[str, str] = {}
        self._profiles: dict[str, SpeakerProfile] = {}
        self._compiled_rules: list[tuple[SpeakerAliasRule, re.Pattern[str]]] = []

        for profile in profiles:
            self.register_profile(profile)
        if alias_map:
            for raw, canonical in alias_map.items():
                self.add_alias(raw, canonical)
        for rule in rules:
            self.add_rule(rule)

    def register_profile(self, profile: SpeakerProfile) -> None:
        """Register a canonical speaker profile and all of its declared aliases."""
        canonical = profile.display_name.strip()
        self._profiles[profile.speaker_id] = profile
        self._register_canonical(canonical)
        self._aliases[_normalize_key(profile.speaker_id)] = canonical
        if profile.email:
            self._aliases[_normalize_key(profile.email)] = canonical
            local_part = profile.email.split("@", 1)[0]
            self._aliases.setdefault(_normalize_key(local_part), canonical)
        for alias in profile.aliases:
            self.add_alias(alias, canonical)

    def add_alias(self, raw_label: str, canonical_name: str) -> None:
        """Map a raw speaker label or nickname to a canonical display name."""
        canonical = canonical_name.strip()
        if not raw_label.strip() or not canonical:
            raise ValueError("Both raw_label and canonical_name must be non-empty.")
        self._register_canonical(canonical)
        self._aliases[_normalize_key(raw_label)] = canonical

    def add_rule(self, rule: SpeakerAliasRule) -> None:
        """Add a regex rule ordered by descending priority."""
        self._register_canonical(rule.canonical_name.strip())
        self._compiled_rules.append((rule, rule.compile()))
        self._compiled_rules.sort(key=lambda item: -item[0].priority)

    def _register_canonical(self, canonical: str) -> None:
        key = _normalize_key(canonical)
        self._canonical_keys.setdefault(key, canonical)
        self._aliases.setdefault(key, canonical)

    def normalize(self, raw_label: str | None) -> NormalizationEvent:
        """Resolve a single raw speaker label and return the resolution audit event."""
        if raw_label is None or not raw_label.strip():
            return NormalizationEvent("", self.unknown_label, "empty_fallback", 0.0)

        cleaned = _PUNCT_TRIM_RE.sub("", _WHITESPACE_RE.sub(" ", raw_label.strip()))
        key = _normalize_key(cleaned)
        if not key:
            return NormalizationEvent(raw_label, self.unknown_label, "empty_fallback", 0.0)

        if key in self._aliases:
            canonical = self._aliases[key]
            strategy = "canonical" if canonical == cleaned else "alias_exact"
            return NormalizationEvent(raw_label, canonical, strategy, 1.0)

        for rule, compiled in self._compiled_rules:
            if compiled.search(cleaned):
                return NormalizationEvent(
                    raw_label,
                    rule.canonical_name.strip(),
                    "regex_rule",
                    0.95,
                )

        generic_match = _GENERIC_SPEAKER_RE.match(cleaned)
        if generic_match:
            index = int(generic_match.group(1))
            # Check alias against standardized generic label before emitting default.
            display_index = index + 1 if self.one_based_generic and index == 0 else index
            standardized = f"{self.generic_prefix} {display_index}"
            std_key = _normalize_key(standardized)
            if std_key in self._aliases:
                return NormalizationEvent(raw_label, self._aliases[std_key], "generic_alias", 0.92)
            raw_std = f"{self.generic_prefix} {index}"
            if _normalize_key(raw_std) in self._aliases:
                return NormalizationEvent(raw_label, self._aliases[_normalize_key(raw_std)], "generic_alias", 0.92)
            return NormalizationEvent(raw_label, standardized, "generic_format", 0.75)

        if self._aliases:
            candidates = get_close_matches(key, list(self._aliases.keys()), n=1, cutoff=self.fuzzy_cutoff)
            if candidates:
                matched_key = candidates[0]
                return NormalizationEvent(raw_label, self._aliases[matched_key], "fuzzy_alias", 0.7)

        titled = self._format_unmapped_name(cleaned)
        return NormalizationEvent(raw_label, titled, "passthrough", 0.5)

    def _format_unmapped_name(self, cleaned: str) -> str:
        """Convert simple all-caps or underscore-delimited names to title case."""
        if "_" in cleaned and " " not in cleaned:
            cleaned = cleaned.replace("_", " ")
        if cleaned.isupper() or cleaned.islower():
            return " ".join(part.capitalize() for part in cleaned.split())
        return cleaned

    def normalize_batch(self, labels: Sequence[str | None]) -> SpeakerNormalizationReport:
        """Normalize a sequence of turn speaker labels and gather statistics."""
        normalized: list[str] = []
        events: list[NormalizationEvent] = []
        counts: dict[str, int] = {}
        unresolved: set[str] = set()

        for raw in labels:
            event = self.normalize(raw)
            normalized.append(event.canonical_name)
            events.append(event)
            counts[event.canonical_name] = counts.get(event.canonical_name, 0) + 1
            if event.strategy in {"passthrough", "empty_fallback", "generic_format"} and raw:
                unresolved.add(raw.strip())

        return SpeakerNormalizationReport(
            normalized_labels=normalized,
            events=events,
            counts=counts,
            unresolved=unresolved,
        )

    def merge_aliases(self, source_label: str, target_canonical: str) -> None:
        """Re-point an existing canonical label or alias to a new target canonical name."""
        target = target_canonical.strip()
        source_key = _normalize_key(source_label)
        old_target = self._aliases.get(source_key)
        self.add_alias(source_label, target)
        if old_target:
            for key, value in list(self._aliases.items()):
                if value == old_target:
                    self._aliases[key] = target

    def export_state(self) -> dict[str, Any]:
        """Export profiles, alias mappings, and regex rules as a JSON-friendly dict."""
        return {
            "generic_prefix": self.generic_prefix,
            "unknown_label": self.unknown_label,
            "one_based_generic": self.one_based_generic,
            "fuzzy_cutoff": self.fuzzy_cutoff,
            "aliases": dict(sorted(self._aliases.items())),
            "profiles": [p.to_dict() for p in self._profiles.values()],
            "rules": [
                {
                    "pattern": rule.pattern,
                    "canonical_name": rule.canonical_name,
                    "priority": rule.priority,
                    "ignore_case": rule.ignore_case,
                }
                for rule, _ in self._compiled_rules
            ],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the normalizer configuration to JSON."""
        return json.dumps(self.export_state(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> SpeakerNormalizer:
        """Reconstruct a normalizer from a JSON string exported by `to_json`."""
        data = json.loads(payload)
        profiles = [
            SpeakerProfile(
                speaker_id=item["speaker_id"],
                display_name=item["display_name"],
                role=item.get("role"),
                email=item.get("email"),
                aliases=tuple(item.get("aliases", ())),
            )
            for item in data.get("profiles", [])
        ]
        rules = [
            SpeakerAliasRule(
                pattern=item["pattern"],
                canonical_name=item["canonical_name"],
                priority=int(item.get("priority", 0)),
                ignore_case=bool(item.get("ignore_case", True)),
            )
            for item in data.get("rules", [])
        ]
        return cls(
            alias_map=data.get("aliases", {}),
            profiles=profiles,
            rules=rules,
            fuzzy_cutoff=float(data.get("fuzzy_cutoff", 0.84)),
            one_based_generic=bool(data.get("one_based_generic", True)),
            generic_prefix=str(data.get("generic_prefix", "Speaker")),
            unknown_label=str(data.get("unknown_label", "Unknown Speaker")),
        )
