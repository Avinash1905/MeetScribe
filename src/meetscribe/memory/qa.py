"""Versioned prompt template registry and grounded meeting Q&A synthesizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from string import Formatter
from typing import Any, Mapping, Protocol, Sequence

from meetscribe.memory.base import Retriever, SearchHit, SearchQuery, estimate_tokens

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _template_fields(template: str) -> frozenset[str]:
    fields: set[str] = set()
    for _, field_name, _, _ in Formatter().parse(template):
        if field_name:
            fields.add(field_name.split(".")[0].split("[")[0])
    return frozenset(fields)


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Versioned prompt template with explicit placeholder metadata."""

    name: str
    version: str
    template: str
    description: str = ""
    required_vars: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        if not self.name or not self.version:
            raise ValueError("Prompt name and version are required")
        object.__setattr__(self, "required_vars", _template_fields(self.template))

    def render(self, **kwargs: Any) -> str:
        """Render the template after validating all required placeholders."""
        missing = self.required_vars - set(kwargs.keys())
        if missing:
            raise KeyError(
                f"Missing template variables for {self.name}@{self.version}: {sorted(missing)}"
            )
        return self.template.format(**kwargs)


class PromptRegistry:
    """Stores versioned prompt templates and resolves latest versions."""

    def __init__(self) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._latest: dict[str, str] = {}

    def register(self, prompt: PromptTemplate, set_latest: bool = True) -> None:
        """Register a versioned prompt template."""
        versions = self._templates.setdefault(prompt.name, {})
        versions[prompt.version] = prompt
        if set_latest or prompt.name not in self._latest:
            self._latest[prompt.name] = prompt.version

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a specific or latest version of a prompt."""
        versions = self._templates.get(name)
        if not versions:
            raise KeyError(f"Unknown prompt: {name}")
        target_version = version or self._latest[name]
        prompt = versions.get(target_version)
        if prompt is None:
            raise KeyError(f"Unknown version {target_version!r} for prompt {name!r}")
        return prompt

    def list_prompts(self) -> dict[str, list[str]]:
        """List registered prompt names and their sorted version identifiers."""
        return {name: sorted(vers.keys()) for name, vers in sorted(self._templates.items())}


def default_prompt_registry() -> PromptRegistry:
    """Create a registry pre-populated with default MeetScribe Q&A prompts."""
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            name="meeting_qa",
            version="v1",
            description="Answer a user question strictly from retrieved transcript context.",
            template=(
                "You are MeetScribe Assistant. Answer the question using ONLY the "
                "meeting excerpts below. Cite sources with [S#] markers.\n\n"
                "Context:\n{context}\n\n"
                "Question: {question}\n\nAnswer:"
            ),
        )
    )
    registry.register(
        PromptTemplate(
            name="decision_recap",
            version="v1",
            description="Summarize decisions supported by retrieved excerpts.",
            template=(
                "List the concrete decisions documented in these excerpts and cite [S#].\n\n"
                "Excerpts:\n{context}\n\nFocus: {question}\n\nDecisions:"
            ),
        )
    )
    return registry


class AnswerGenerator(Protocol):
    """Protocol for LLM backends synthesizing text from a rendered prompt."""

    def generate(self, prompt: str) -> str:
        """Produce a textual response for `prompt`."""
        ...


@dataclass(frozen=True, slots=True)
class QAResponse:
    """Structured result returned by `MeetingQASynthesizer`."""

    question: str
    answer: str
    prompt_name: str
    prompt_version: str
    hits: tuple[SearchHit, ...]
    prompt_rendered: str
    context_tokens: int


class ExtractiveFallbackGenerator:
    """Deterministic sentence-selection generator requiring no external LLM."""

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate_from_hits(self, question: str, hits: Sequence[SearchHit]) -> str:
        """Select the highest-overlap sentences from retrieved hits with `[S#]` tags."""
        if not hits:
            return "No relevant meeting excerpts were found to answer this question."
        q_terms = {w for w in _WORD_RE.findall(question.lower()) if len(w) > 2}
        scored: list[tuple[float, int, str]] = []
        for idx, hit in enumerate(hits, start=1):
            for sent in _SENTENCE_RE.split(hit.text.replace("\n", " ")):
                clean = sent.strip()
                if not clean:
                    continue
                s_terms = set(_WORD_RE.findall(clean.lower()))
                overlap = len(q_terms & s_terms)
                score = overlap + (0.01 * hit.score)
                scored.append((score, idx, clean))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen: list[str] = []
        seen: set[str] = set()
        for _, idx, sentence in scored:
            norm = sentence.lower()
            if norm in seen:
                continue
            seen.add(norm)
            chosen.append(f"{sentence} [S{idx}]")
            if len(chosen) >= self.max_sentences:
                break
        return " ".join(chosen) if chosen else "Insufficient context to answer."

    def generate(self, prompt: str) -> str:
        """Return a short notice when invoked directly without hit metadata."""
        return prompt.splitlines()[-1] if prompt else ""


def format_context_block(
    hits: Sequence[SearchHit], max_tokens: int = 1200
) -> tuple[str, list[SearchHit], int]:
    """Pack top search hits into a numbered `[S#]` context block within budget."""
    lines: list[str] = []
    included: list[SearchHit] = []
    total_tokens = 0
    for hit in hits:
        label = f"S{len(included) + 1}"
        speakers = ", ".join(hit.speakers) if hit.speakers else "Unknown"
        block = f"[{label}] (meeting={hit.meeting_id}, speakers={speakers})\n{hit.text.strip()}"
        block_tokens = estimate_tokens(block)
        if included and total_tokens + block_tokens > max_tokens:
            break
        lines.append(block)
        included.append(hit)
        total_tokens += block_tokens
    return "\n\n".join(lines), included, total_tokens


class MeetingQASynthesizer:
    """Orchestrates retrieval, prompt rendering, and grounded answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        registry: PromptRegistry | None = None,
        generator: AnswerGenerator | None = None,
        max_context_tokens: int = 1200,
    ) -> None:
        self.retriever = retriever
        self.registry = registry or default_prompt_registry()
        self.generator = generator
        self.max_context_tokens = max_context_tokens
        self._fallback = ExtractiveFallbackGenerator()

    def answer(
        self,
        question: str,
        top_k: int = 5,
        prompt_name: str = "meeting_qa",
        prompt_version: str | None = None,
        meeting_ids: tuple[str, ...] | None = None,
        extra_vars: Mapping[str, Any] | None = None,
    ) -> QAResponse:
        """Retrieve relevant meeting context and synthesize a grounded answer."""
        query = SearchQuery(text=question, top_k=top_k, meeting_ids=meeting_ids)
        raw_hits = self.retriever.search(query)
        context_text, included_hits, used_tokens = format_context_block(
            raw_hits, max_tokens=self.max_context_tokens
        )
        template = self.registry.get(prompt_name, prompt_version)
        variables: dict[str, Any] = {
            "context": context_text or "(no matching excerpts)",
            "question": question,
            **(extra_vars or {}),
        }
        rendered = template.render(**variables)
        if self.generator is not None:
            answer_text = self.generator.generate(rendered)
        else:
            answer_text = self._fallback.generate_from_hits(question, included_hits)
        return QAResponse(
            question=question,
            answer=answer_text,
            prompt_name=template.name,
            prompt_version=template.version,
            hits=tuple(included_hits),
            prompt_rendered=rendered,
            context_tokens=used_tokens,
        )
