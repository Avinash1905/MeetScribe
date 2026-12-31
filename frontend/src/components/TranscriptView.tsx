import React, { useMemo, useState } from "react";
import type { SpeakerSegment } from "../types";

export interface TranscriptViewProps {
  segments: SpeakerSegment[];
  highlightQuery?: string;
}

function formatMs(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes.toString().padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`;
}

export const TranscriptView: React.FC<TranscriptViewProps> = ({ segments, highlightQuery = "" }) => {
  const [speakerFilter, setSpeakerFilter] = useState<string>("all");
  const [query, setQuery] = useState<string>(highlightQuery);

  const speakers = useMemo(
    () => Array.from(new Set(segments.map((s) => s.speaker))).sort(),
    [segments]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return segments.filter((seg) => {
      if (speakerFilter !== "all" && seg.speaker !== speakerFilter) return false;
      if (q && !seg.text.toLowerCase().includes(q) && !seg.speaker.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [segments, speakerFilter, query]);

  return (
    <section className="transcript-view" aria-label="Transcript">
      <div className="transcript-controls">
        <input
          type="search"
          aria-label="Filter transcript"
          placeholder="Filter transcript..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          aria-label="Filter by speaker"
          value={speakerFilter}
          onChange={(e) => setSpeakerFilter(e.target.value)}
        >
          <option value="all">All speakers</option>
          {speakers.map((speaker) => (
            <option key={speaker} value={speaker}>
              {speaker}
            </option>
          ))}
        </select>
      </div>
      {filtered.length === 0 ? (
        <p className="transcript-empty">No transcript segments match the current filter.</p>
      ) : (
        <ol className="transcript-segments">
          {filtered.map((seg) => (
            <li key={seg.id} className="transcript-segment">
              <span className="segment-time">[{formatMs(seg.start_ms)}]</span>{" "}
              <strong className="segment-speaker">{seg.speaker}:</strong>{" "}
              <span className="segment-text">{seg.text}</span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
};
