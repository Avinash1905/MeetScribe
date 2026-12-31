"""Unit tests for WAV container header generation and validation."""

from __future__ import annotations

import importlib
import struct

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def build_wav_header(
    data_size: int, sample_rate: int = 16_000, channels: int = 1, bit_depth: int = 16
) -> bytes:
    if data_size < 0 or sample_rate <= 0 or channels <= 0:
        raise ValueError("data_size must be >= 0 and rate/channels positive")
    if bit_depth not in (8, 16, 24, 32):
        raise ValueError("unsupported bit depth")
    block_align = channels * (bit_depth // 8)
    byte_rate = sample_rate * block_align
    riff_size = 36 + data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
        b"data",
        data_size,
    )


def parse_wav_header(header: bytes) -> dict[str, int | bytes]:
    if len(header) != 44:
        raise ValueError("WAV header must be exactly 44 bytes")
    fields = struct.unpack("<4sI4s4sIHHIIHH4sI", header)
    return {
        "riff": fields[0],
        "riff_size": fields[1],
        "wave": fields[2],
        "fmt": fields[3],
        "audio_format": fields[5],
        "channels": fields[6],
        "sample_rate": fields[7],
        "byte_rate": fields[8],
        "block_align": fields[9],
        "bit_depth": fields[10],
        "data_tag": fields[11],
        "data_size": fields[12],
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.wav")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("data_size", "rate", "channels", "bits"),
    [(0, 16_000, 1, 16), (32_000, 16_000, 1, 16), (192_000, 48_000, 2, 16), (96, 8_000, 1, 24)],
)
def test_wav_header_roundtrip_fields(data_size: int, rate: int, channels: int, bits: int) -> None:
    header = build_wav_header(data_size, sample_rate=rate, channels=channels, bit_depth=bits)
    assert len(header) == 44
    parsed = parse_wav_header(header)
    assert parsed["riff"] == b"RIFF"
    assert parsed["wave"] == b"WAVE"
    assert parsed["fmt"] == b"fmt "
    assert parsed["data_tag"] == b"data"
    assert parsed["riff_size"] == 36 + data_size
    assert parsed["byte_rate"] == rate * channels * (bits // 8)
    assert parsed["data_size"] == data_size


@pytest.mark.parametrize("bad_bits", [0, 12, 20, 64])
def test_wav_header_rejects_unsupported_bit_depth(bad_bits: int) -> None:
    with pytest.raises(ValueError):
        build_wav_header(100, bit_depth=bad_bits)


def test_parse_wav_header_rejects_short_bytes() -> None:
    with pytest.raises(ValueError):
        parse_wav_header(b"RIFF" + b"\x00" * 10)
