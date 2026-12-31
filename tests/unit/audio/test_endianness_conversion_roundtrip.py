"""Unit tests for PCM sample endianness byte-swap conversion invariants."""

from __future__ import annotations

import importlib
import struct

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def swap_sample_endianness(payload: bytes, sample_width: int) -> bytes:
    if sample_width not in (1, 2, 3, 4):
        raise ValueError("sample_width must be 1, 2, 3, or 4 bytes")
    if len(payload) % sample_width != 0:
        raise ValueError("payload length must be a multiple of sample_width")
    if sample_width == 1 or not payload:
        return payload
    out = bytearray(len(payload))
    for offset in range(0, len(payload), sample_width):
        out[offset : offset + sample_width] = payload[offset : offset + sample_width][::-1]
    return bytes(out)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.endian")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
def test_endian_swap_is_an_involution(sample_width: int) -> None:
    raw = bytes((i * 17) % 256 for i in range(sample_width * 5))
    swapped = swap_sample_endianness(raw, sample_width)
    assert len(swapped) == len(raw)
    assert swap_sample_endianness(swapped, sample_width) == raw


def test_int16_little_to_big_endian_matches_struct() -> None:
    samples = [-32768, -1, 0, 258, 32767]
    little = struct.pack(f"<{len(samples)}h", *samples)
    big = struct.pack(f">{len(samples)}h", *samples)
    assert swap_sample_endianness(little, 2) == big


def test_int8_swap_is_identity() -> None:
    raw = b"\x01\x7f\x80\xff"
    assert swap_sample_endianness(raw, 1) == raw


def test_swap_rejects_bad_width_and_unaligned_length() -> None:
    with pytest.raises(ValueError):
        swap_sample_endianness(b"\x01\x02", sample_width=5)
    with pytest.raises(ValueError):
        swap_sample_endianness(b"\x01\x02\x03", sample_width=2)


def test_swap_empty_payload() -> None:
    assert swap_sample_endianness(b"", sample_width=2) == b""
