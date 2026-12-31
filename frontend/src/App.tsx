import React, { useCallback, useEffect, useState } from "react";
import { MeetScribeApi, defaultApi } from "./api";
import { ActionItems } from "./components/ActionItems";
import { MeetingList } from "./components/MeetingList";
import { SpeakerStats } from "./components/SpeakerStats";
import { SummaryPanel } from "./components/SummaryPanel";
import { TranscriptView } from "./components/TranscriptView";
import { UploadAudio } from "./components/UploadAudio";
import type {
  ActionItem,
  CreateMeetingPayload,
  Meeting,
  Priority,
  SpeakerSegment,
  SpeakerStat,
  SummaryResponse,
  UploadAudioPayload,
} from "./types";

export interface AppProps {
  api?: MeetScribeApi;
}

export const App: React.FC<AppProps> = ({ api = defaultApi }) => {
  const [meetings, setMeetings] = useState<Meeting[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [segments, setSegments] = useState<SpeakerSegment[]>([]);
  const [speakers, setSpeakers] = useState<SpeakerStat[]>([]);
  const [summary, setSummary] = useState<SummaryResponse | null>(null);
  const [actions, setActions] = useState<ActionItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadMeetingDetail = useCallback(
    async (meetingId: string) => {
      try {
        const [tr, sp, sm, ac] = await Promise.all([
          api.getTranscript(meetingId),
          api.getSpeakerStats(meetingId),
          api.getSummary(meetingId),
          api.listActionItems(meetingId),
        ]);
        setSegments(tr.segments);
        setSpeakers(sp.speakers);
        setSummary(sm);
        setActions(ac.items);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load meeting details.");
      }
    },
    [api]
  );

  const loadMeetings = useCallback(async () => {
    try {
      const data = await api.listMeetings();
      setMeetings(data.items);
      if (!selectedId && data.items.length > 0) {
        setSelectedId(data.items[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load meetings.");
    }
  }, [api, selectedId]);

  useEffect(() => {
    void loadMeetings();
  }, [loadMeetings]);

  useEffect(() => {
    if (selectedId) {
      void loadMeetingDetail(selectedId);
    }
  }, [selectedId, loadMeetingDetail]);

  const handleCreateAndUpload = async (
    meetingPayload: CreateMeetingPayload,
    audioPayload: UploadAudioPayload
  ) => {
    const created = await api.createMeeting(meetingPayload);
    await api.uploadAudio(created.id, audioPayload);
    const list = await api.listMeetings();
    setMeetings(list.items);
    setSelectedId(created.id);
    await loadMeetingDetail(created.id);
  };

  const handleToggleAction = async (item: ActionItem) => {
    const nextStatus = item.status === "done" ? "open" : "done";
    const updated = await api.updateActionItem(item.id, { status: nextStatus });
    setActions((prev) => prev.map((a) => (a.id === item.id ? updated : a)));
  };

  const handleAddAction = async (title: string, owner: string, priority: Priority) => {
    if (!selectedId) return;
    const created = await api.createActionItem({
      meeting_id: selectedId,
      title,
      owner,
      priority,
    });
    setActions((prev) => [created, ...prev]);
  };

  const handleRegenerateSummary = async () => {
    if (!selectedId) return;
    const next = await api.getSummary(selectedId, true);
    setSummary(next);
  };

  return (
    <div className="meetscribe-app">
      <header className="app-header">
        <h1>MeetScribe</h1>
        <p>Meeting transcription, summaries, action items, and speaker insights.</p>
      </header>
      {error && (
        <div role="alert" className="app-error">
          {error}
        </div>
      )}
      <main className="app-layout">
        <aside className="app-sidebar">
          <UploadAudio onCreateAndUpload={handleCreateAndUpload} />
          <MeetingList
            meetings={meetings}
            selectedId={selectedId}
            onSelect={setSelectedId}
          />
        </aside>
        <section className="app-detail">
          <SummaryPanel summary={summary} onRegenerate={handleRegenerateSummary} />
          <SpeakerStats speakers={speakers} />
          <ActionItems
            items={actions}
            onToggleDone={(item) => void handleToggleAction(item)}
            onAdd={selectedId ? (t, o, p) => void handleAddAction(t, o, p) : undefined}
          />
          <TranscriptView segments={segments} />
        </section>
      </main>
    </div>
  );
};

export default App;
