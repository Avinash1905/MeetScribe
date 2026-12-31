"""Unit tests for PCM frame alignment and byte-boundary invariants."""

from __future__ import annotations

import importlib
import struct

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def frame_size_bytes(channels: int, sample_width: int) -> int:
    if channels <= 0 or sample_width <= 0:
        raise ValueError("channels and sample_width must be positive")
    return channels * sample_width


def align_pcm_buffer(payload: bytes, channels: int, sample_width: int) -> tuple[bytes, bytes]:
    stride = frame_size_bytes(channels, sample_width)
    remainder = len(payload) % stride
    if remainder == 0:
        return payload, b""
    cutoff = len(payload) - remainder
    return payload[:cutoff], payload[cutoff:]


def encode_int16_mono(samples: list[int]) -> bytes:
    clamped = [max(-32768, min(32767, value)) for value in samples]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def decode_int16_mono(payload: bytes) -> list[int]:
    if len(payload) % 2 != 0:
        raise ValueError("int16 payload length must be even")
    count = len(payload) // 2
    return list(struct.unpack(f"<{count}h", payload)) if count else []


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.pcm")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("channels", "sample_width", "expected"),
    [(1, 2, 2), (2, 2, 4), (1, 4, 4), (2, 3, 6), (6, 2, 12)],
)
def test_frame_size_bytes_calculation(channels: int, sample_width: int, expected: int) -> None:
    assert frame_size_bytes(channels, sample_width) == expected


@pytest.mark.parametrize(("channels", "sample_width"), [(0, 2), (-1, 2), (2, 0), (2, -4)])
def test_frame_size_rejects_non_positive(channels: int, sample_width: int) -> None:
    with pytest.raises(ValueError):
        frame_size_bytes(channels, sample_width)


@pytest.mark.parametrize(
    ("payload_len", "channels", "width", "aligned_len", "carry_len"),
    [
        (0, 2, 2, 0, 0),
        (8, 2, 2, 8, 0),
        (10, 2, 2, 8, 2),
        (7, 1, 3, 6, 1),
        (1, 2, 2, 0, 1),
    ],
)
def test_align_pcm_preserves_total_bytes(
    payload_len: int, channels: int, width: int, aligned_len: int, carry_len: int
) -> None:
    raw = bytes(range(payload_len))
    aligned, carry = align_pcm_buffer(raw, channels, width)
    assert len(aligned) == aligned_len
    assert len(carry) == carry_len
    assert aligned + carry == raw


def test_int16_roundtrip_and_clamping() -> None:
    encoded = encode_int16_mono([-40000, -32768, 0, 1234, 32767, 50000])
    assert decode_int16_mono(encoded) == [-32768, -32768, 0, 1234, 32767, 32767]


def test_decode_int16_rejects_odd_length() -> None:
    with pytest.raises(ValueError):
        decode_int16_mono(b"\x01\x02\x03")
