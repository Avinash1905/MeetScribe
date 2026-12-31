import React, { useState } from "react";
import type { CreateMeetingPayload, UploadAudioPayload } from "../types";

export interface UploadAudioProps {
  onCreateAndUpload: (
    meeting: CreateMeetingPayload,
    audio: UploadAudioPayload
  ) => Promise<void> | void;
  disabled?: boolean;
}

export const UploadAudio: React.FC<UploadAudioProps> = ({ onCreateAndUpload, disabled = false }) => {
  const [title, setTitle] = useState("");
  const [filename, setFilename] = useState("recording.wav");
  const [transcriptText, setTranscriptText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!title.trim()) {
      setError("Meeting title is required.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await onCreateAndUpload(
        { title: title.trim() },
        {
          filename: filename.trim() || "recording.wav",
          transcript_text: transcriptText.trim() || undefined,
          size_bytes: transcriptText.length,
        }
      );
      setTitle("");
      setTranscriptText("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form className="upload-audio-form" onSubmit={handleSubmit} aria-label="Upload Meeting">
      <h3>New Meeting / Upload Audio</h3>
      <label>
        Title
        <input
          type="text"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Weekly Engineering Sync"
          disabled={disabled || submitting}
        />
      </label>
      <label>
        Audio Filename
        <input
          type="text"
          value={filename}
          onChange={(e) => setFilename(e.target.value)}
          disabled={disabled || submitting}
        />
      </label>
      <label>
        Transcript (optional)
        <textarea
          value={transcriptText}
          onChange={(e) => setTranscriptText(e.target.value)}
          placeholder="Alice: Welcome everyone.&#10;Bob: Let's review the release plan."
          rows={3}
          disabled={disabled || submitting}
        />
      </label>
      {error && (
        <div role="alert" className="form-error">
          {error}
        </div>
      )}
      <button type="submit" disabled={disabled || submitting}>
        {submitting ? "Uploading..." : "Upload Meeting"}
      </button>
    </form>
  );
};
