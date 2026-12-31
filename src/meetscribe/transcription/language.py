"""Multi-language Unicode, punctuation, script, and filler normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata


_PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
})

_DIGIT_MAP = str.maketrans({
    **{chr(0x0660 + i): str(i) for i in range(10)},  # Arabic-Indic
    **{chr(0x06F0 + i): str(i) for i in range(10)},  # Extended Arabic-Indic
    **{chr(0x0966 + i): str(i) for i in range(10)},  # Devanagari
})

_FILLER_PATTERNS: dict[str, re.Pattern[str]] = {
    "en": re.compile(r"\b(?:um+|uh+|er+|ah+|hmm+|you know|i mean)\b[,\s]*", re.IGNORECASE),
    "es": re.compile(r"\b(?:eh+|este+|bueno|o sea|pues)\b[,\s]*", re.IGNORECASE),
    "fr": re.compile(r"\b(?:euh+|bah+|ben|du coup|en fait)\b[,\s]*", re.IGNORECASE),
    "de": re.compile(r"\b(?:äh+|ähm+|hm+|sozusagen|halt)\b[,\s]*", re.IGNORECASE),
}

_FRENCH_SPACE_BEFORE_RE = re.compile(r"\s*([;:!?])")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_RTL_LANGS = frozenset({"ar", "he", "fa", "ur"})
_CJK_LANGS = frozenset({"zh", "ja", "ko"})


@dataclass(frozen=True)
class LanguageProfile:
    """Resolved language configuration derived from a BCP-47 locale tag."""

    tag: str
    primary: str
    region: str | None
    is_rtl: bool
    is_cjk: bool


@dataclass(frozen=True)
class NormalizationOptions:
    """Feature flags governing text normalization behavior."""

    unicode_form: str = "NFC"
    normalize_punctuation: bool = True
    fold_fullwidth_ascii: bool = True
    fold_digits_to_ascii: bool = True
    strip_fillers: bool = False
    normalize_spacing: bool = True
    lowercase: bool = False


@dataclass
class NormalizationResult:
    """Normalized transcript text along with script and change diagnostics."""

    text: str
    language: LanguageProfile
    script_distribution: dict[str, float] = field(default_factory=dict)
    fillers_removed: int = 0
    changed: bool = False


def canonicalize_locale(tag: str | None) -> LanguageProfile:
    """Parse and canonicalize a BCP-47 language tag (e.g., `en_us` -> `en-US`)."""
    raw = (tag or "en").strip().replace("_", "-")
    parts = [p for p in raw.split("-") if p]
    primary = parts[0].lower() if parts else "en"
    region = parts[1].upper() if len(parts) > 1 and len(parts[1]) == 2 else None
    canonical = f"{primary}-{region}" if region else primary
    return LanguageProfile(
        tag=canonical,
        primary=primary,
        region=region,
        is_rtl=primary in _RTL_LANGS,
        is_cjk=primary in _CJK_LANGS,
    )


def detect_script(char: str) -> str:
    """Classify a single non-space character into a coarse Unicode script bucket."""
    code = ord(char)
    if 0x0041 <= code <= 0x024F:
        return "Latin"
    if 0x0400 <= code <= 0x04FF:
        return "Cyrillic"
    if 0x0600 <= code <= 0x06FF:
        return "Arabic"
    if 0x0590 <= code <= 0x05FF:
        return "Hebrew"
    if 0x0900 <= code <= 0x097F:
        return "Devanagari"
    if 0x3040 <= code <= 0x30FF:
        return "Japanese"
    if 0x4E00 <= code <= 0x9FFF:
        return "CJK"
    if 0xAC00 <= code <= 0xD7AF:
        return "Hangul"
    if char.isdigit():
        return "Digit"
    if unicodedata.category(char).startswith("P"):
        return "Punctuation"
    return "Other"


def _fold_fullwidth(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            chars.append(chr(code - 0xFEE0))
        elif code == 0x3000:
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars)


class LanguageNormalizer:
    """Normalize multilingual transcripts into consistent Unicode and style form."""

    def __init__(self, options: NormalizationOptions | None = None) -> None:
        self.options = options or NormalizationOptions()

    def script_distribution(self, text: str) -> dict[str, float]:
        """Compute proportional Unicode script usage across alphabetic characters."""
        counts: dict[str, int] = {}
        total = 0
        for ch in text:
            if ch.isspace():
                continue
            bucket = detect_script(ch)
            if bucket in {"Punctuation", "Digit", "Other"}:
                continue
            counts[bucket] = counts.get(bucket, 0) + 1
            total += 1
        if total == 0:
            return {}
        return {
            script: round(count / total, 4)
            for script, count in sorted(counts.items(), key=lambda item: -item[1])
        }

    def infer_direction(self, text: str, language: LanguageProfile | None = None) -> str:
        """Infer reading direction (`ltr` or `rtl`) from language and script mix."""
        if language and language.is_rtl:
            return "rtl"
        dist = self.script_distribution(text)
        rtl_share = dist.get("Arabic", 0.0) + dist.get("Hebrew", 0.0)
        return "rtl" if rtl_share > 0.5 else "ltr"

    def normalize(self, text: str, language_tag: str = "en") -> NormalizationResult:
        """Apply configured multilingual normalization steps to `text`."""
        profile = canonicalize_locale(language_tag)
        opts = self.options
        updated = unicodedata.normalize(opts.unicode_form, text)

        if opts.fold_fullwidth_ascii:
            updated = _fold_fullwidth(updated)
        if opts.normalize_punctuation:
            updated = updated.translate(_PUNCT_MAP)
        if opts.fold_digits_to_ascii:
            updated = updated.translate(_DIGIT_MAP)

        fillers_removed = 0
        if opts.strip_fillers and profile.primary in _FILLER_PATTERNS:
            pattern = _FILLER_PATTERNS[profile.primary]
            updated, fillers_removed = pattern.subn("", updated)

        if opts.normalize_spacing:
            updated = _MULTI_SPACE_RE.sub(" ", updated).strip()
            if profile.primary == "fr":
                updated = _FRENCH_SPACE_BEFORE_RE.sub(r"\u00a0\1", updated)
            elif not profile.is_cjk:
                updated = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", updated)
            updated = _MULTI_SPACE_RE.sub(" ", updated).strip()

        if opts.lowercase:
            updated = updated.lower()

        return NormalizationResult(
            text=updated,
            language=profile,
            script_distribution=self.script_distribution(updated),
            fillers_removed=fillers_removed,
            changed=updated != text,
        )

    def normalize_many(
        self,
        items: list[tuple[str, str]],
    ) -> list[NormalizationResult]:
        """Normalize a batch of `(text, language_tag)` pairs."""
        return [self.normalize(text, lang) for text, lang in items]
