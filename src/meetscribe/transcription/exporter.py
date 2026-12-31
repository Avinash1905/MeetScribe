"""Exporters rendering MeetScribe transcripts to Markdown, TXT, and DOCX outlines."""

from __future__ import annotations

from dataclasses import dataclass, field
import textwrap
from typing import Any, Sequence
from xml.sax.saxutils import escape as xml_escape


def format_timestamp(seconds: float) -> str:
    """Format a non-negative duration in seconds as `HH:MM:SS` or `MM:SS`."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class ExportSegment:
    """Normalized transcript segment prepared for export."""

    speaker: str
    text: str
    start: float
    end: float
    confidence: float | None = None


@dataclass(frozen=True)
class ExportDocument:
    """Complete meeting transcript payload with optional metadata and summary."""

    title: str
    segments: tuple[ExportSegment, ...]
    recorded_at: str | None = None
    participants: tuple[str, ...] = ()
    summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        """Return total span covered by segments in seconds."""
        if not self.segments:
            return 0.0
        return max(0.0, max(s.end for s in self.segments) - min(s.start for s in self.segments))


@dataclass(frozen=True)
class ExportOptions:
    """Formatting preferences shared across transcript exporters."""

    include_timestamps: bool = True
    include_speakers: bool = True
    include_metadata: bool = True
    include_confidence: bool = False
    group_consecutive_speaker: bool = True
    line_width: int = 88
    max_group_gap_seconds: float = 15.0


class TranscriptExporter:
    """Render transcript documents into Markdown, plain text, or DOCX outlines."""

    def __init__(self, options: ExportOptions | None = None) -> None:
        self.options = options or ExportOptions()

    def _group_segments(self, segments: Sequence[ExportSegment]) -> list[ExportSegment]:
        if not self.options.group_consecutive_speaker or not segments:
            return list(segments)
        grouped: list[ExportSegment] = [segments[0]]
        for seg in segments[1:]:
            prev = grouped[-1]
            gap = seg.start - prev.end
            if seg.speaker == prev.speaker and gap <= self.options.max_group_gap_seconds:
                merged_conf = None
                if prev.confidence is not None and seg.confidence is not None:
                    merged_conf = round((prev.confidence + seg.confidence) * 0.5, 4)
                grouped[-1] = ExportSegment(
                    speaker=prev.speaker,
                    text=f"{prev.text.strip()} {seg.text.strip()}".strip(),
                    start=prev.start,
                    end=max(prev.end, seg.end),
                    confidence=merged_conf,
                )
            else:
                grouped.append(seg)
        return grouped

    def _format_header_label(self, seg: ExportSegment) -> str:
        parts: list[str] = []
        if self.options.include_timestamps:
            parts.append(f"[{format_timestamp(seg.start)}]")
        if self.options.include_speakers:
            parts.append(seg.speaker)
        if self.options.include_confidence and seg.confidence is not None:
            parts.append(f"({seg.confidence:.0%})")
        return " ".join(parts)

    def to_markdown(self, doc: ExportDocument) -> str:
        """Render the transcript as structured GitHub-Flavored Markdown."""
        lines: list[str] = [f"# {doc.title}", ""]
        if self.options.include_metadata:
            lines.append("| Field | Value |")
            lines.append("| --- | --- |")
            if doc.recorded_at:
                lines.append(f"| Recorded | {doc.recorded_at} |")
            lines.append(f"| Duration | {format_timestamp(doc.duration_seconds)} |")
            if doc.participants:
                lines.append(f"| Participants | {', '.join(doc.participants)} |")
            for key, value in sorted(doc.metadata.items()):
                lines.append(f"| {key} | {value} |")
            lines.append("")

        if doc.summary:
            lines.extend(["## Summary", "", doc.summary.strip(), ""])

        lines.extend(["## Transcript", ""])
        for seg in self._group_segments(doc.segments):
            label = self._format_header_label(seg)
            if label:
                lines.append(f"**{label}**  ")
            lines.append(seg.text.strip())
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def to_text(self, doc: ExportDocument) -> str:
        """Render the transcript as cleanly wrapped plain text."""
        width = max(40, self.options.line_width)
        lines: list[str] = [doc.title, "=" * len(doc.title)]
        if self.options.include_metadata:
            if doc.recorded_at:
                lines.append(f"Recorded: {doc.recorded_at}")
            lines.append(f"Duration: {format_timestamp(doc.duration_seconds)}")
            if doc.participants:
                lines.append(f"Participants: {', '.join(doc.participants)}")
        lines.append("")

        if doc.summary:
            lines.append("SUMMARY")
            lines.append("-------")
            lines.extend(textwrap.wrap(doc.summary.strip(), width=width))
            lines.append("")

        lines.append("TRANSCRIPT")
        lines.append("----------")
        for seg in self._group_segments(doc.segments):
            label = self._format_header_label(seg)
            if label:
                lines.append(label)
            wrapped = textwrap.wrap(seg.text.strip(), width=width) or [""]
            lines.extend(f"  {row}" for row in wrapped)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def to_docx_outline(self, doc: ExportDocument) -> dict[str, Any]:
        """Build a DOCX-compatible structural outline dictionary."""
        blocks: list[dict[str, Any]] = [
            {"style": "Title", "level": 0, "text": doc.title},
        ]
        if self.options.include_metadata:
            meta_items: list[str] = [f"Duration: {format_timestamp(doc.duration_seconds)}"]
            if doc.recorded_at:
                meta_items.insert(0, f"Recorded: {doc.recorded_at}")
            if doc.participants:
                meta_items.append(f"Participants: {', '.join(doc.participants)}")
            blocks.append({"style": "Subtitle", "level": 0, "text": " | ".join(meta_items)})

        if doc.summary:
            blocks.append({"style": "Heading1", "level": 1, "text": "Summary"})
            blocks.append({"style": "Normal", "level": 0, "text": doc.summary.strip()})

        blocks.append({"style": "Heading1", "level": 1, "text": "Transcript"})
        for seg in self._group_segments(doc.segments):
            label = self._format_header_label(seg)
            if label:
                blocks.append({"style": "Heading2", "level": 2, "text": label})
            blocks.append({
                "style": "Normal",
                "level": 0,
                "text": seg.text.strip(),
                "start": seg.start,
                "end": seg.end,
                "speaker": seg.speaker,
            })

        return {
            "title": doc.title,
            "paragraph_count": len(blocks),
            "duration_seconds": round(doc.duration_seconds, 3),
            "blocks": blocks,
        }

    def to_docx_xml(self, doc: ExportDocument) -> str:
        """Render the DOCX outline as minimal WordprocessingML (`word/document.xml`)."""
        outline = self.to_docx_outline(doc)
        paragraphs: list[str] = []
        for block in outline["blocks"]:
            style = xml_escape(str(block["style"]))
            content = xml_escape(str(block["text"]))
            paragraphs.append(
                f'    <w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
                f'<w:r><w:t xml:space="preserve">{content}</w:t></w:r></w:p>'
            )
        body = "\n".join(paragraphs)
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
            "  <w:body>\n"
            f"{body}\n"
            "  </w:body>\n"
            "</w:document>\n"
        )
