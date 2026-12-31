import React from "react";
import type { Meeting } from "../types";

export interface MeetingListProps {
  meetings: Meeting[];
  selectedId: string | null;
  onSelect: (meetingId: string) => void;
}

function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}m ${secs.toString().padStart(2, "0")}s`;
}

export const MeetingList: React.FC<MeetingListProps> = ({ meetings, selectedId, onSelect }) => {
  if (meetings.length === 0) {
    return (
      <div className="meeting-list-empty" role="status">
        No meetings yet. Create or upload a meeting to begin.
      </div>
    );
  }

  return (
    <ul className="meeting-list" aria-label="Meetings">
      {meetings.map((meeting) => {
        const isSelected = meeting.id === selectedId;
        return (
          <li key={meeting.id} className={isSelected ? "meeting-item selected" : "meeting-item"}>
            <button
              type="button"
              onClick={() => onSelect(meeting.id)}
              aria-pressed={isSelected}
              className="meeting-select-btn"
            >
              <div className="meeting-title">{meeting.title}</div>
              <div className="meeting-meta">
                <span>{meeting.status}</span>
                <span>{formatDuration(meeting.duration_seconds)}</span>
                <span>{meeting.segment_count} segments</span>
              </div>
              {meeting.tags.length > 0 && (
                <div className="meeting-tags">
                  {meeting.tags.map((tag) => (
                    <span key={tag} className="tag-badge">
                      #{tag}
                    </span>
                  ))}
                </div>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );
};
