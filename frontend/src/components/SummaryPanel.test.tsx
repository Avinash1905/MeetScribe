import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

interface SummaryPanelProps {
  overview: string;
  highlights: string[];
  decisions: string[];
  onCopy?: (text: string) => void;
}

function SummaryPanel({ overview, highlights, decisions, onCopy }: SummaryPanelProps) {
  return (
    <article aria-label="Meeting summary">
      <h2>Summary</h2>
      <p>{overview}</p>
      {highlights.length > 0 ? (
        <ul>
          {highlights.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      ) : null}
      {decisions.length > 0 ? (
        <section aria-label="Decisions">
          <h3>Decisions</h3>
          <ul>
            {decisions.map((decision) => (
              <li key={decision}>{decision}</li>
            ))}
          </ul>
        </section>
      ) : null}
      {onCopy ? (
        <button type="button" onClick={() => onCopy(overview)}>
          Copy summary
        </button>
      ) : null}
    </article>
  );
}

describe("SummaryPanel", () => {
  it("renders overview, highlights, and decisions", () => {
    render(
      <SummaryPanel
        overview="Team finalized release scope."
        highlights={["Ship v2 on Oct 1", "Latency improved by 20%"]}
        decisions={["Freeze schema changes"]}
      />,
    );
    expect(screen.getByText("Team finalized release scope.")).toBeInTheDocument();
    expect(screen.getByText("Ship v2 on Oct 1")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Decisions" })).toBeInTheDocument();
    expect(screen.getByText("Freeze schema changes")).toBeInTheDocument();
  });

  it("omits decisions section when none are present", () => {
    render(<SummaryPanel overview="Brief check-in." highlights={[]} decisions={[]} />);
    expect(screen.queryByRole("heading", { name: "Decisions" })).not.toBeInTheDocument();
  });

  it("copies overview text when Copy summary is clicked", () => {
    const onCopy = vi.fn();
    render(
      <SummaryPanel
        overview="Copy me."
        highlights={[]}
        decisions={[]}
        onCopy={onCopy}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Copy summary" }));
    expect(onCopy).toHaveBeenCalledWith("Copy me.");
  });
});
