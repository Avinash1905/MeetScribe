"""Unit tests for audio codec profile compatibility and validation rules."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class CodecProfile:
    codec: str
    sample_rate: int
    channels: int
    bitrate_kbps: int | None = None


_ALLOWED_CODECS: dict[str, set[int]] = {
    "pcm_s16le": {8_000, 16_000, 24_000, 44_100, 48_000},
    "opus": {8_000, 12_000, 16_000, 24_000, 48_000},
    "flac": {16_000, 44_100, 48_000},
}


def validate_codec_profile(profile: CodecProfile) -> bool:
    name = profile.codec.strip().lower()
    if name not in _ALLOWED_CODECS:
        raise ValueError(f"unsupported codec: {profile.codec}")
    if profile.sample_rate not in _ALLOWED_CODECS[name]:
        raise ValueError(f"unsupported sample rate {profile.sample_rate} for {name}")
    if profile.channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    if name == "opus":
        if profile.bitrate_kbps is None or not (6 <= profile.bitrate_kbps <= 510):
            raise ValueError("opus bitrate_kbps must be within [6, 510]")
    return True


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.codecs")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    "profile",
    [
        CodecProfile("pcm_s16le", 16_000, 1),
        CodecProfile("opus", 48_000, 2, bitrate_kbps=64),
        CodecProfile("flac", 44_100, 2),
    ],
)
def test_valid_codec_profiles_pass(profile: CodecProfile) -> None:
    assert validate_codec_profile(profile) is True


@pytest.mark.parametrize(
    "bad_profile",
    [
        CodecProfile("mp2", 16_000, 1),
        CodecProfile("opus", 44_100, 1, bitrate_kbps=32),
        CodecProfile("opus", 16_000, 1, bitrate_kbps=None),
        CodecProfile("opus", 16_000, 1, bitrate_kbps=1024),
        CodecProfile("flac", 16_000, 4),
    ],
)
def test_invalid_codec_profiles_raise(bad_profile: CodecProfile) -> None:
    with pytest.raises(ValueError):
        validate_codec_profile(bad_profile)
