import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

interface MeetingItem {
  id: string;
  title: string;
  status: "completed" | "processing" | "failed";
  durationLabel: string;
}

interface MeetingListProps {
  meetings: MeetingItem[];
  selectedId?: string;
  onSelect: (id: string) => void;
}

function MeetingList({ meetings, selectedId, onSelect }: MeetingListProps) {
  if (meetings.length === 0) {
    return <p role="status">No meetings found</p>;
  }
  return (
    <ul aria-label="Meetings">
      {meetings.map((meeting) => (
        <li key={meeting.id}>
          <button
            type="button"
            aria-current={meeting.id === selectedId ? "true" : undefined}
            onClick={() => onSelect(meeting.id)}
          >
            <span>{meeting.title}</span>
            <span>{meeting.status}</span>
            <span>{meeting.durationLabel}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

describe("MeetingList", () => {
  const sampleMeetings: MeetingItem[] = [
    { id: "m-1", title: "Weekly Sync", status: "completed", durationLabel: "32:10" },
    { id: "m-2", title: "Design Review", status: "processing", durationLabel: "18:45" },
  ];

  it("renders empty state when no meetings are provided", () => {
    render(<MeetingList meetings={[]} onSelect={vi.fn()} />);
    expect(screen.getByRole("status")).toHaveTextContent("No meetings found");
  });

  it("renders meeting titles, statuses, and durations", () => {
    render(<MeetingList meetings={sampleMeetings} selectedId="m-1" onSelect={vi.fn()} />);
    expect(screen.getByText("Weekly Sync")).toBeInTheDocument();
    expect(screen.getByText("completed")).toBeInTheDocument();
    expect(screen.getByText("Design Review")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Weekly Sync/i })).toHaveAttribute(
      "aria-current",
      "true",
    );
  });

  it("invokes onSelect with the clicked meeting id", () => {
    const onSelect = vi.fn();
    render(<MeetingList meetings={sampleMeetings} onSelect={onSelect} />);
    fireEvent.click(screen.getByRole("button", { name: /Design Review/i }));
    expect(onSelect).toHaveBeenCalledTimes(1);
    expect(onSelect).toHaveBeenCalledWith("m-2");
  });
});
