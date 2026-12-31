"""Configurable PII detection and redaction for meeting transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import re
from typing import Callable, Iterable, Mapping


class PIICategory(str, Enum):
    """Supported sensitive-data categories."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IP_ADDRESS = "IP_ADDRESS"
    API_KEY = "API_KEY"
    DOB = "DOB"
    CUSTOM = "CUSTOM"


def _passes_luhn(raw: str) -> bool:
    """Validate candidate payment card numbers using the Luhn checksum."""
    digits = [int(ch) for ch in raw if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _valid_ipv4(raw: str) -> bool:
    parts = raw.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


@dataclass(frozen=True)
class _DetectorRule:
    category: PIICategory
    pattern: re.Pattern[str]
    priority: int
    validator: Callable[[str], bool] | None = None


_DEFAULT_RULES: tuple[_DetectorRule, ...] = (
    _DetectorRule(
        PIICategory.API_KEY,
        re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"),
        priority=100,
    ),
    _DetectorRule(
        PIICategory.SSN,
        re.compile(r"\b(?!000|666|9\d{2})\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}\b"),
        priority=95,
    ),
    _DetectorRule(
        PIICategory.CREDIT_CARD,
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        priority=90,
        validator=_passes_luhn,
    ),
    _DetectorRule(
        PIICategory.EMAIL,
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        priority=85,
    ),
    _DetectorRule(
        PIICategory.DOB,
        re.compile(
            r"(?i)(?:dob|date of birth|born on)[:\s]+(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}-\d{2}-\d{2})"
        ),
        priority=80,
    ),
    _DetectorRule(
        PIICategory.IP_ADDRESS,
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        priority=70,
        validator=_valid_ipv4,
    ),
    _DetectorRule(
        PIICategory.PHONE,
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
        priority=65,
    ),
)


@dataclass(frozen=True)
class RedactionPolicy:
    """Configuration controlling which PII types are redacted and how."""

    categories: frozenset[PIICategory] = frozenset(PIICategory)
    strategy: str = "placeholder"  # placeholder | mask | partial | hash | vault
    mask_char: str = "*"
    hash_salt: str = "meetscribe"
    custom_patterns: Mapping[str, str] = field(default_factory=dict)
    allowlist: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.strategy not in {"placeholder", "mask", "partial", "hash", "vault"}:
            raise ValueError(f"Unsupported redaction strategy: {self.strategy!r}")


@dataclass(frozen=True)
class RedactionSpan:
    """Record describing a single redacted entity occurrence."""

    category: PIICategory
    start: int
    end: int
    replacement: str
    label: str = ""


@dataclass
class RedactionResult:
    """Redacted text together with audit spans, counts, and optional vault map."""

    redacted_text: str
    spans: list[RedactionSpan] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    vault: dict[str, str] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        """Total number of spans replaced."""
        return len(self.spans)


class TranscriptRedactor:
    """Detect and scrub sensitive PII from transcript text safely."""

    def __init__(self, policy: RedactionPolicy | None = None) -> None:
        self.policy = policy or RedactionPolicy()
        self._rules: list[_DetectorRule] = list(_DEFAULT_RULES)
        self._custom_rules: list[tuple[str, re.Pattern[str]]] = [
            (label, re.compile(pattern))
            for label, pattern in self.policy.custom_patterns.items()
        ]
        self._allowlist_cf = {item.casefold() for item in self.policy.allowlist}

    def _collect_candidates(self, text: str) -> list[tuple[int, int, int, PIICategory, str]]:
        candidates: list[tuple[int, int, int, PIICategory, str]] = []
        for rule in self._rules:
            if rule.category not in self.policy.categories:
                continue
            for match in rule.pattern.finditer(text):
                raw = match.group(0)
                if raw.casefold() in self._allowlist_cf:
                    continue
                if rule.validator and not rule.validator(raw):
                    continue
                candidates.append((match.start(), match.end(), rule.priority, rule.category, rule.category.value))

        if PIICategory.CUSTOM in self.policy.categories:
            for label, compiled in self._custom_rules:
                for match in compiled.finditer(text):
                    raw = match.group(0)
                    if raw.casefold() in self._allowlist_cf:
                        continue
                    candidates.append((match.start(), match.end(), 99, PIICategory.CUSTOM, label.upper()))
        return candidates

    def _resolve_overlaps(
        self,
        candidates: Iterable[tuple[int, int, int, PIICategory, str]],
    ) -> list[tuple[int, int, PIICategory, str]]:
        """Select non-overlapping matches prioritizing higher priority and longer spans."""
        ordered = sorted(candidates, key=lambda item: (-item[2], -(item[1] - item[0]), item[0]))
        chosen: list[tuple[int, int, PIICategory, str]] = []
        for start, end, _prio, category, label in ordered:
            if any(not (end <= c_start or start >= c_end) for c_start, c_end, _, _ in chosen):
                continue
            chosen.append((start, end, category, label))
        chosen.sort(key=lambda item: item[0])
        return chosen

    def _format_replacement(
        self,
        raw: str,
        label: str,
        vault_counter: int,
    ) -> str:
        strategy = self.policy.strategy
        if strategy == "placeholder":
            return f"[REDACTED:{label}]"
        if strategy == "mask":
            return self.policy.mask_char * len(raw)
        if strategy == "partial":
            if len(raw) <= 4:
                return self.policy.mask_char * len(raw)
            return f"{self.policy.mask_char * (len(raw) - 4)}{raw[-4:]}"
        if strategy == "hash":
            digest = hashlib.sha256(f"{self.policy.hash_salt}:{raw}".encode("utf-8")).hexdigest()[:10]
            return f"[{label}#{digest}]"
        return f"<{label}_{vault_counter:03d}>"

    def redact(self, text: str) -> RedactionResult:
        """Redact detected PII spans from `text` and return audit metadata."""
        if not text:
            return RedactionResult("")
        selected = self._resolve_overlaps(self._collect_candidates(text))
        if not selected:
            return RedactionResult(text)

        pieces: list[str] = []
        spans: list[RedactionSpan] = []
        counts: dict[str, int] = {}
        vault: dict[str, str] = {}
        cursor = 0

        for idx, (start, end, category, label) in enumerate(selected, start=1):
            pieces.append(text[cursor:start])
            raw = text[start:end]
            replacement = self._format_replacement(raw, label, idx)
            if self.policy.strategy == "vault":
                vault[replacement] = raw
            pieces.append(replacement)
            spans.append(RedactionSpan(category, start, end, replacement, label))
            counts[label] = counts.get(label, 0) + 1
            cursor = end

        pieces.append(text[cursor:])
        return RedactionResult("".join(pieces), spans, counts, vault)

    def restore(self, redacted_text: str, vault: Mapping[str, str]) -> str:
        """Restore vault-tokenized text using the mapping emitted by `redact`."""
        restored = redacted_text
        for token, original in vault.items():
            restored = restored.replace(token, original)
        return restored
