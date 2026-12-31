import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

interface TranscriptSegment {
  id: string;
  speaker: string;
  timestamp: string;
  text: string;
}

interface TranscriptViewProps {
  segments: TranscriptSegment[];
  query?: string;
  onSeek: (segmentId: string) => void;
}

function TranscriptView({ segments, query = "", onSeek }: TranscriptViewProps) {
  const needle = query.trim().toLowerCase();
  const visible = needle
    ? segments.filter(
        (s) =>
          s.text.toLowerCase().includes(needle) || s.speaker.toLowerCase().includes(needle),
      )
    : segments;

  if (visible.length === 0) {
    return <p role="status">No matching transcript lines</p>;
  }

  return (
    <ol aria-label="Transcript">
      {visible.map((seg) => (
        <li key={seg.id}>
          <button type="button" onClick={() => onSeek(seg.id)}>
            {seg.timestamp}
          </button>
          <strong>{seg.speaker}</strong>
          <span>{seg.text}</span>
        </li>
      ))}
    </ol>
  );
}

describe("TranscriptView", () => {
  const segments: TranscriptSegment[] = [
    { id: "s1", speaker: "Alice", timestamp: "00:00", text: "Welcome to Q3 planning." },
    { id: "s2", speaker: "Bob", timestamp: "00:12", text: "Latency dropped twenty percent." },
  ];

  it("renders all transcript segments in order", () => {
    render(<TranscriptView segments={segments} onSeek={vi.fn()} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("Welcome to Q3 planning.")).toBeInTheDocument();
  });

  it("filters segments by search query", () => {
    render(<TranscriptView segments={segments} query="latency" onSeek={vi.fn()} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByText("Bob")).toBeInTheDocument();
  });

  it("calls onSeek when a timestamp button is clicked", () => {
    const onSeek = vi.fn();
    render(<TranscriptView segments={segments} onSeek={onSeek} />);
    fireEvent.click(screen.getByRole("button", { name: "00:12" }));
    expect(onSeek).toHaveBeenCalledWith("s2");
  });

  it("displays empty message when filter matches nothing", () => {
    render(<TranscriptView segments={segments} query="zzzz" onSeek={vi.fn()} />);
    expect(screen.getByRole("status")).toHaveTextContent("No matching transcript lines");
  });
});
