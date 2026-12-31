import React from "react";
import type { SpeakerStat } from "../types";

export interface SpeakerStatsProps {
  speakers: SpeakerStat[];
}

export const SpeakerStats: React.FC<SpeakerStatsProps> = ({ speakers }) => {
  if (speakers.length === 0) {
    return <p className="speaker-stats-empty">No speaker statistics available.</p>;
  }

  return (
    <section className="speaker-stats" aria-label="Speaker Statistics">
      <h3>Speaker Breakdown</h3>
      <ul>
        {speakers.map((stat) => (
          <li key={stat.speaker} className="speaker-stat-row">
            <div className="speaker-stat-label">
              <strong>{stat.speaker}</strong>{" "}
              <span>
                {stat.talk_time_pct.toFixed(1)}% ({stat.word_count} words)
              </span>
            </div>
            <div className="speaker-bar-track" aria-hidden="true">
              <div
                className="speaker-bar-fill"
                style={{ width: `${Math.min(100, Math.max(0, stat.talk_time_pct))}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
};
