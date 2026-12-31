import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

interface SpeakerStatRow {
  speakerId: string;
  name: string;
  talkSeconds: number;
  sharePct: number;
  wordsPerMinute: number;
}

function SpeakerStats({ rows }: { rows: SpeakerStatRow[] }) {
  if (rows.length === 0) {
    return <p role="status">No speaker data</p>;
  }
  const ordered = [...rows].sort((a, b) => b.talkSeconds - a.talkSeconds);
  return (
    <table aria-label="Speaker statistics">
      <thead>
        <tr>
          <th>Speaker</th>
          <th>Share</th>
          <th>WPM</th>
        </tr>
      </thead>
      <tbody>
        {ordered.map((row) => (
          <tr key={row.speakerId}>
            <td>{row.name}</td>
            <td>{row.sharePct.toFixed(1)}%</td>
            <td>{row.wordsPerMinute}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

describe("SpeakerStats", () => {
  it("renders empty state when no speakers exist", () => {
    render(<SpeakerStats rows={[]} />);
    expect(screen.getByRole("status")).toHaveTextContent("No speaker data");
  });

  it("sorts speakers descending by talk time and formats share percentages", () => {
    render(
      <SpeakerStats
        rows={[
          { speakerId: "s2", name: "Bob", talkSeconds: 30, sharePct: 33.3, wordsPerMinute: 145 },
          { speakerId: "s1", name: "Alice", talkSeconds: 60, sharePct: 66.7, wordsPerMinute: 132 },
        ]}
      />,
    );
    const bodyRows = screen.getAllByRole("row").slice(1);
    expect(bodyRows).toHaveLength(2);
    expect(bodyRows[0]).toHaveTextContent("Alice");
    expect(bodyRows[0]).toHaveTextContent("66.7%");
    expect(bodyRows[1]).toHaveTextContent("Bob");
    expect(bodyRows[1]).toHaveTextContent("33.3%");
  });
});
