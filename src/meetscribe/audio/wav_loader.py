"""Pure-stdlib WAV header inspector, PCM decoder, and energy-frame reader."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from meetscribe.audio.base import AudioBuffer, AudioMetadata, EnergyFrame
from meetscribe.core.exceptions import AudioFormatError, AudioIOError


def inspect_wav_header(path: str | Path) -> AudioMetadata:
    """Read WAV header metadata without decoding the PCM sample payload."""
    target = Path(path)
    try:
        with wave.open(str(target), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            frame_count = wav.getnframes()
    except wave.Error as exc:
        raise AudioFormatError(
            f"Invalid WAV container: {target}",
            context={"path": str(target)},
            cause=exc,
        ) from exc
    except OSError as exc:
        raise AudioIOError(
            f"Failed to read WAV file: {target}",
            context={"path": str(target)},
            cause=exc,
        ) from exc

    if sample_rate <= 0:
        raise AudioFormatError(f"WAV file has invalid sample rate {sample_rate}: {target}")
    duration = frame_count / float(sample_rate)
    return AudioMetadata(
        sample_rate_hz=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frame_count=frame_count,
        duration_seconds=duration,
        format_name="wav",
        source_path=str(target),
    )


def decode_pcm_mono(raw_bytes: bytes, *, channels: int, sample_width: int) -> list[float]:
    """Decode interleaved little-endian PCM bytes into normalized mono floats in ``[-1, 1]``."""
    if channels < 1:
        raise AudioFormatError(f"Invalid channel count: {channels}")
    if sample_width not in {1, 2, 3, 4}:
        raise AudioFormatError(f"Unsupported PCM sample width: {sample_width} bytes")

    frame_bytes = channels * sample_width
    if frame_bytes == 0 or len(raw_bytes) % frame_bytes != 0:
        usable = (len(raw_bytes) // frame_bytes) * frame_bytes
        raw_bytes = raw_bytes[:usable]

    total_samples = len(raw_bytes) // sample_width
    if total_samples == 0:
        return []

    raw_values: list[float] = []
    if sample_width == 1:
        # 8-bit PCM WAV samples are unsigned [0, 255].
        raw_values = [(byte - 128) / 128.0 for byte in raw_bytes]
    elif sample_width == 2:
        ints = struct.unpack(f"<{total_samples}h", raw_bytes)
        raw_values = [val / 32768.0 for val in ints]
    elif sample_width == 3:
        for offset in range(0, len(raw_bytes), 3):
            b0, b1, b2 = raw_bytes[offset], raw_bytes[offset + 1], raw_bytes[offset + 2]
            value = b0 | (b1 << 8) | (b2 << 16)
            if value & 0x800000:
                value -= 0x1000000
            raw_values.append(value / 8388608.0)
    else:
        ints = struct.unpack(f"<{total_samples}i", raw_bytes)
        raw_values = [val / 2147483648.0 for val in ints]

    if channels == 1:
        return raw_values

    mono: list[float] = []
    for idx in range(0, len(raw_values), channels):
        frame = raw_values[idx : idx + channels]
        mono.append(sum(frame) / float(channels))
    return mono


def compute_energy_frames(
    samples: list[float] | tuple[float, ...],
    *,
    sample_rate_hz: int,
    frame_duration_ms: int = 30,
) -> tuple[EnergyFrame, ...]:
    """Compute windowed RMS, peak amplitude, and zero-crossing rate per frame."""
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if frame_duration_ms <= 0:
        raise ValueError("frame_duration_ms must be positive")
    if not samples:
        return ()

    frame_size = max(1, int(sample_rate_hz * frame_duration_ms / 1000.0))
    frames: list[EnergyFrame] = []

    for index, start in enumerate(range(0, len(samples), frame_size)):
        chunk = samples[start : start + frame_size]
        n = len(chunk)
        sum_sq = sum(s * s for s in chunk)
        rms = math.sqrt(sum_sq / n)
        peak = max(abs(s) for s in chunk)
        crossings = 0
        for prev, curr in zip(chunk, chunk[1:], strict=False):
            if (prev >= 0.0 > curr) or (prev < 0.0 <= curr):
                crossings += 1
        zcr = crossings / float(max(1, n - 1))
        frames.append(
            EnergyFrame(
                index=index,
                start_seconds=start / float(sample_rate_hz),
                end_seconds=(start + n) / float(sample_rate_hz),
                rms=rms,
                peak=peak,
                zcr=zcr,
            )
        )
    return tuple(frames)


class WavLoader:
    """AudioLoader implementation backed by Python's stdlib ``wave`` module."""

    supported_extensions: tuple[str, ...] = (".wav", ".wave")

    def __init__(self, *, frame_duration_ms: int = 30) -> None:
        self.frame_duration_ms = frame_duration_ms

    def can_load(self, path: Path) -> bool:
        """Return True if ``path`` has a WAV extension."""
        return path.suffix.lower() in self.supported_extensions

    def load(self, path: Path) -> AudioBuffer:
        """Load a WAV file into normalized mono samples and energy frames."""
        metadata = inspect_wav_header(path)
        try:
            with wave.open(str(path), "rb") as wav:
                raw_bytes = wav.readframes(wav.getnframes())
        except wave.Error as exc:
            raise AudioFormatError(
                f"Failed to decode WAV frames from {path}",
                context={"path": str(path)},
                cause=exc,
            ) from exc
        except OSError as exc:
            raise AudioIOError(
                f"I/O failure while reading WAV data from {path}",
                context={"path": str(path)},
                cause=exc,
            ) from exc

        mono = decode_pcm_mono(
            raw_bytes,
            channels=metadata.channels,
            sample_width=metadata.sample_width_bytes,
        )
        frames = compute_energy_frames(
            mono,
            sample_rate_hz=metadata.sample_rate_hz,
            frame_duration_ms=self.frame_duration_ms,
        )
        return AudioBuffer(metadata=metadata, samples=tuple(mono), frames=frames)


def generate_sine_wav(
    path: str | Path,
    *,
    frequency_hz: float = 440.0,
    duration_seconds: float = 1.0,
    sample_rate_hz: int = 16000,
    amplitude: float = 0.5,
) -> Path:
    """Write a mono 16-bit PCM sine wave WAV file for testing and diagnostics."""
    target = Path(path)
    total_frames = int(duration_seconds * sample_rate_hz)
    pcm = bytearray()
    for idx in range(total_frames):
        sample = amplitude * math.sin(2.0 * math.pi * frequency_hz * idx / sample_rate_hz)
        clamped = max(-1.0, min(1.0, sample))
        pcm.extend(struct.pack("<h", int(clamped * 32767)))
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(bytes(pcm))
    return target
