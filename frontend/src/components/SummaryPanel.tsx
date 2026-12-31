import React from "react";
import type { SummaryResponse } from "../types";

export interface SummaryPanelProps {
  summary: SummaryResponse | null;
  onRegenerate?: () => void;
}

export const SummaryPanel: React.FC<SummaryPanelProps> = ({ summary, onRegenerate }) => {
  if (!summary) {
    return (
      <section className="summary-panel" aria-label="Meeting Summary">
        <h3>Summary</h3>
        <p>Select a meeting to view its summary.</p>
      </section>
    );
  }

  return (
    <section className="summary-panel" aria-label="Meeting Summary">
      <div className="summary-header">
        <h3>Summary</h3>
        {onRegenerate && (
          <button type="button" onClick={onRegenerate}>
            Regenerate
          </button>
        )}
      </div>
      <p className="summary-overview">{summary.overview}</p>
      {summary.key_points.length > 0 && (
        <div>
          <h4>Key Points</h4>
          <ul>
            {summary.key_points.map((point, idx) => (
              <li key={idx}>{point}</li>
            ))}
          </ul>
        </div>
      )}
      {summary.decisions.length > 0 && (
        <div>
          <h4>Decisions</h4>
          <ul>
            {summary.decisions.map((decision, idx) => (
              <li key={idx}>{decision}</li>
            ))}
          </ul>
        </div>
      )}
      {summary.topics.length > 0 && (
        <div className="summary-topics">
          <h4>Topics</h4>
          {summary.topics.map((topic) => (
            <span key={topic.label} className="topic-chip">
              {topic.label}
            </span>
          ))}
        </div>
      )}
    </section>
  );
};
