import React, { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const ALLOWED_EXTS = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"];

interface UploadAudioProps {
  onUpload: (file: File) => void;
  disabled?: boolean;
}

function UploadAudio({ onUpload, disabled = false }: UploadAudioProps) {
  const [error, setError] = useState<string | null>(null);

  const handleChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      setError("Unsupported audio format");
      return;
    }
    setError(null);
    onUpload(file);
  };

  return (
    <section aria-label="Upload audio">
      <label htmlFor="audio-file-input">Audio file</label>
      <input
        id="audio-file-input"
        type="file"
        accept="audio/*"
        disabled={disabled}
        onChange={handleChange}
      />
      {error ? <p role="alert">{error}</p> : null}
    </section>
  );
}

describe("UploadAudio", () => {
  it("accepts a supported audio file and invokes onUpload", () => {
    const onUpload = vi.fn();
    render(<UploadAudio onUpload={onUpload} />);
    const input = screen.getByLabelText("Audio file");
    const file = new File(["RIFF"], "standup.wav", { type: "audio/wav" });

    fireEvent.change(input, { target: { files: [file] } });
    expect(onUpload).toHaveBeenCalledTimes(1);
    expect(onUpload).toHaveBeenCalledWith(file);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows an error alert for unsupported extensions", () => {
    const onUpload = vi.fn();
    render(<UploadAudio onUpload={onUpload} />);
    const input = screen.getByLabelText("Audio file");
    const badFile = new File(["bin"], "notes.pdf", { type: "application/pdf" });

    fireEvent.change(input, { target: { files: [badFile] } });
    expect(onUpload).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("Unsupported audio format");
  });

  it("disables file selection when disabled prop is true", () => {
    render(<UploadAudio onUpload={vi.fn()} disabled />);
    expect(screen.getByLabelText("Audio file")).toBeDisabled();
  });
});
