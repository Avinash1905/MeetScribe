import "@testing-library/jest-dom";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import type { MeetScribeApi } from "./api";
import { ActionItems } from "./components/ActionItems";
import { MeetingList } from "./components/MeetingList";
import { SummaryPanel } from "./components/SummaryPanel";
import { TranscriptView } from "./components/TranscriptView";
import type { ActionItem, Meeting, SpeakerSegment, SummaryResponse } from "./types";

const sampleMeeting: Meeting = {
  id: "mtg_1",
  title: "Q4 Architecture Review",
  status: "transcribed",
  created_at: "2026-01-15T10:00:00Z",
  duration_seconds: 185,
  participants: ["Alice", "Bob"],
  tags: ["eng", "arch"],
  language: "en",
  audio_filename: "q4.wav",
  audio_bytes: 2048,
  segment_count: 2,
};

const sampleSegments: SpeakerSegment[] = [
  {
    id: "seg_1",
    speaker: "Alice",
    start_ms: 0,
    end_ms: 5000,
    text: "We agreed to migrate the search index.",
    confidence: 0.96,
  },
  {
    id: "seg_2",
    speaker: "Bob",
    start_ms: 5500,
    end_ms: 10000,
    text: "I will draft the rollout checklist tomorrow.",
    confidence: 0.94,
  },
];

const sampleSummary: SummaryResponse = {
  meeting_id: "mtg_1",
  overview: "Q4 Architecture Review included 2 transcript segments across 2 speaker(s).",
  key_points: ["We agreed to migrate the search index."],
  decisions: ["We agreed to migrate the search index."],
  topics: [{ label: "Search", score: 0.6, keywords: ["search"], segment_ids: ["seg_1"] }],
  generated_at: "2026-01-15T10:05:00Z",
};

const sampleAction: ActionItem = {
  id: "act_1",
  meeting_id: "mtg_1",
  title: "Draft rollout checklist",
  owner: "Bob",
  priority: "high",
  status: "open",
  created_at: "2026-01-15T10:06:00Z",
};

describe("MeetScribe UI components", () => {
  it("renders MeetingList empty state", () => {
    render(<MeetingList meetings={[]} selectedId={null} onSelect={vi.fn()} />);
    expect(screen.getByRole("status")).toHaveTextContent(/no meetings yet/i);
  });

  it("filters TranscriptView by speaker", () => {
    render(<TranscriptView segments={sampleSegments} />);
    expect(screen.getByText(/migrate the search index/i)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/filter by speaker/i), { target: { value: "Bob" } });
    expect(screen.queryByText(/migrate the search index/i)).not.toBeInTheDocument();
    expect(screen.getByText(/draft the rollout checklist/i)).toBeInTheDocument();
  });

  it("renders SummaryPanel decisions and topics", () => {
    render(<SummaryPanel summary={sampleSummary} />);
    expect(screen.getByText("Decisions")).toBeInTheDocument();
    expect(screen.getByText("Search")).toBeInTheDocument();
  });

  it("toggles action items via callback", () => {
    const onToggle = vi.fn();
    render(<ActionItems items={[sampleAction]} onToggleDone={onToggle} />);
    fireEvent.click(screen.getByRole("checkbox"));
    expect(onToggle).toHaveBeenCalledWith(sampleAction);
  });

  it("loads and renders meeting details in App", async () => {
    const mockApi = {
      listMeetings: vi.fn().mockResolvedValue({ items: [sampleMeeting], total: 1 }),
      getTranscript: vi.fn().mockResolvedValue({
        meeting_id: "mtg_1",
        segments: sampleSegments,
        full_text: "",
        word_count: 14,
      }),
      getSpeakerStats: vi.fn().mockResolvedValue({
        meeting_id: "mtg_1",
        total_talk_time_ms: 9500,
        speakers: [
          { speaker: "Alice", segment_count: 1, word_count: 7, talk_time_ms: 5000, talk_time_pct: 52.6 },
          { speaker: "Bob", segment_count: 1, word_count: 7, talk_time_ms: 4500, talk_time_pct: 47.4 },
        ],
      }),
      getSummary: vi.fn().mockResolvedValue(sampleSummary),
      listActionItems: vi.fn().mockResolvedValue({ items: [sampleAction], total: 1 }),
      updateActionItem: vi.fn().mockResolvedValue({ ...sampleAction, status: "done" }),
      createMeeting: vi.fn(),
      uploadAudio: vi.fn(),
      createActionItem: vi.fn(),
    } as unknown as MeetScribeApi;

    render(<App api={mockApi} />);
    expect(screen.getByRole("heading", { name: "MeetScribe" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Q4 Architecture Review")).toBeInTheDocument();
    });
    expect(screen.getByText("Draft rollout checklist")).toBeInTheDocument();
    expect(screen.getByText(/52\.6%/)).toBeInTheDocument();
  });
});
