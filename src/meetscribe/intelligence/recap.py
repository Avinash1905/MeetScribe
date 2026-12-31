"""Executive recap and reusable bullet-template builder for meeting outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult


@dataclass(frozen=True)
class RecapSectionSpec:
    """Definition of a section rendered inside a recap template."""

    key: str
    heading: str
    empty_text: str = "None captured."
    max_items: int = 8
    numbered: bool = False


@dataclass(frozen=True)
class RecapTemplate:
    """Named layout describing the order and headings of a meeting recap."""

    template_id: str
    title_prefix: str
    sections: tuple[RecapSectionSpec, ...]
    include_header_stats: bool = True


_BUILTIN_TEMPLATES: dict[str, RecapTemplate] = {
    "executive": RecapTemplate(
        template_id="executive",
        title_prefix="Executive Recap",
        sections=(
            RecapSectionSpec("highlights", "Executive Summary"),
            RecapSectionSpec("decisions", "Key Decisions", numbered=True),
            RecapSectionSpec("action_items", "Action Items", max_items=12),
            RecapSectionSpec("risks", "Risks & Escalations"),
            RecapSectionSpec("open_questions", "Open Questions"),
        ),
    ),
    "standup": RecapTemplate(
        template_id="standup",
        title_prefix="Daily Standup",
        sections=(
            RecapSectionSpec("completed", "Completed"),
            RecapSectionSpec("planned", "Next Up"),
            RecapSectionSpec("blockers", "Blockers"),
            RecapSectionSpec("action_items", "Follow-ups"),
        ),
    ),
    "retrospective": RecapTemplate(
        template_id="retrospective",
        title_prefix="Sprint Retrospective",
        sections=(
            RecapSectionSpec("went_well", "What Went Well"),
            RecapSectionSpec("needs_improvement", "What To Improve"),
            RecapSectionSpec("action_items", "Action Commitments", numbered=True),
            RecapSectionSpec("risks", "Watchlist"),
        ),
    ),
    "sales_call": RecapTemplate(
        template_id="sales_call",
        title_prefix="Customer Call Brief",
        sections=(
            RecapSectionSpec("highlights", "Customer Context"),
            RecapSectionSpec("requirements", "Key Requirements"),
            RecapSectionSpec("objections", "Concerns & Risks"),
            RecapSectionSpec("action_items", "Next Steps"),
        ),
    ),
}


@dataclass
class RecapPayload:
    """Structured content mapped onto a `RecapTemplate`."""

    meeting_title: str
    date_label: str = ""
    duration_minutes: float | None = None
    participants: tuple[str, ...] = ()
    sections: Mapping[str, Sequence[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class RenderedRecap:
    """Rendered recap output in both Markdown and plain-text forms."""

    template_id: str
    markdown: str
    plain_text: str
    bullet_count: int


def _truncate_bullet(text: str, max_len: int = 220) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class RecapBuilder:
    """Render concise executive recaps and structured bullet digests from findings."""

    name = "recap_builder"
    version = "1.0.0"

    def __init__(self, custom_templates: Mapping[str, RecapTemplate] | None = None) -> None:
        self._templates: dict[str, RecapTemplate] = dict(_BUILTIN_TEMPLATES)
        if custom_templates:
            self._templates.update(custom_templates)

    def available_templates(self) -> list[str]:
        """Return sorted template identifiers."""
        return sorted(self._templates.keys())

    def get_template(self, template_id: str) -> RecapTemplate:
        """Look up a template by identifier."""
        if template_id not in self._templates:
            raise KeyError(f"Unknown recap template: {template_id!r}")
        return self._templates[template_id]

    def build(
        self,
        payload: RecapPayload,
        *,
        template_id: str = "executive",
    ) -> RenderedRecap:
        """Render `payload` using the specified template."""
        template = self.get_template(template_id)
        md_lines: list[str] = [f"# {template.title_prefix}: {payload.meeting_title}", ""]
        txt_lines: list[str] = [f"{template.title_prefix}: {payload.meeting_title}", "=" * 48]

        if template.include_header_stats:
            meta: list[str] = []
            if payload.date_label:
                meta.append(f"**Date:** {payload.date_label}")
            if payload.duration_minutes is not None:
                meta.append(f"**Duration:** {payload.duration_minutes:.0f} min")
            if payload.participants:
                meta.append(f"**Attendees:** {', '.join(payload.participants)}")
            if meta:
                md_lines.append(" | ".join(meta))
                md_lines.append("")
                txt_lines.append(" | ".join(m.replace("**", "") for m in meta))
                txt_lines.append("")

        bullet_count = 0
        for spec in template.sections:
            raw_items = [item.strip() for item in payload.sections.get(spec.key, ()) if item.strip()]
            items = [_truncate_bullet(item) for item in raw_items[: spec.max_items]]
            md_lines.append(f"## {spec.heading}")
            txt_lines.append(spec.heading.upper())
            if not items:
                md_lines.append(f"- _{spec.empty_text}_")
                txt_lines.append(f"  - {spec.empty_text}")
            else:
                for idx, item in enumerate(items, start=1):
                    prefix = f"{idx}." if spec.numbered else "-"
                    md_lines.append(f"{prefix} {item}")
                    txt_lines.append(f"  {prefix} {item}")
                    bullet_count += 1
            md_lines.append("")
            txt_lines.append("")

        return RenderedRecap(
            template_id=template.template_id,
            markdown="\n".join(md_lines).rstrip() + "\n",
            plain_text="\n".join(txt_lines).rstrip() + "\n",
            bullet_count=bullet_count,
        )

    def from_results(
        self,
        request: AnalysisRequest,
        results: Mapping[str, AnalysisResult],
        *,
        template_id: str = "executive",
    ) -> RenderedRecap:
        """Assemble a recap payload directly from upstream analyzer outputs."""
        sections: dict[str, list[str]] = {}
        kind_to_section = {
            "summary_sentence": "highlights",
            "decision": "decisions",
            "action_item": "action_items",
            "risk": "risks",
            "open_question": "open_questions",
            "blocker": "blockers",
        }
        for res in results.values():
            for finding in res.findings:
                target = kind_to_section.get(finding.kind)
                if not target:
                    continue
                prefix = f"{finding.speaker}: " if finding.speaker and finding.kind != "summary_sentence" else ""
                sections.setdefault(target, []).append(f"{prefix}{finding.text}")

        if "highlights" not in sections and request.utterances:
            sections["highlights"] = [f"{u.speaker}: {u.text}" for u in request.utterances[:3]]

        duration_min = request.total_duration_seconds / 60.0 if request.utterances else request.metadata.scheduled_duration_minutes
        payload = RecapPayload(
            meeting_title=request.metadata.title,
            date_label=request.metadata.started_at or "",
            duration_minutes=duration_min,
            participants=request.metadata.participants or request.speakers,
            sections=sections,
        )
        return self.build(payload, template_id=template_id)

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Generate a lightweight recap directly from a raw meeting request."""
        template_id = str(request.options.get("template_id", "executive"))
        rendered = self.from_results(request, {}, template_id=template_id)
        finding = AnalysisFinding(
            kind="recap",
            text=rendered.markdown,
            confidence=0.8,
            attributes={"template_id": rendered.template_id, "bullet_count": rendered.bullet_count},
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=(finding,),
            metrics={"template_id": rendered.template_id, "bullet_count": rendered.bullet_count},
            summary=rendered.plain_text,
        )
