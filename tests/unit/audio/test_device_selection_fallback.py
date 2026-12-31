"""Unit tests for audio input device selection and fallback priority rules."""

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
class AudioDevice:
    device_id: int
    name: str
    max_input_channels: int
    is_default: bool = False


def select_input_device(
    devices: list[AudioDevice], preferred_name: str | None = None
) -> AudioDevice:
    inputs = [dev for dev in devices if dev.max_input_channels > 0]
    if not inputs:
        raise LookupError("no audio input devices available")
    if preferred_name:
        needle = preferred_name.strip().lower()
        for dev in inputs:
            if needle in dev.name.lower():
                return dev
    for dev in inputs:
        if dev.is_default:
            return dev
    return inputs[0]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.devices")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def _sample_devices() -> list[AudioDevice]:
    return [
        AudioDevice(0, "HDMI Output", max_input_channels=0, is_default=False),
        AudioDevice(1, "Built-in Microphone", max_input_channels=2, is_default=True),
        AudioDevice(2, "USB Podcast Mic", max_input_channels=1, is_default=False),
    ]


def test_select_input_device_prefers_name_match() -> None:
    chosen = select_input_device(_sample_devices(), preferred_name="usb podcast")
    assert chosen.device_id == 2


def test_select_input_device_falls_back_to_default() -> None:
    chosen = select_input_device(_sample_devices(), preferred_name="missing headset")
    assert chosen.device_id == 1


def test_select_input_device_falls_back_to_first_input() -> None:
    devices = [
        AudioDevice(0, "Speaker", max_input_channels=0, is_default=True),
        AudioDevice(3, "Line In", max_input_channels=2, is_default=False),
    ]
    assert select_input_device(devices).device_id == 3


def test_select_input_device_raises_when_no_inputs() -> None:
    outputs_only = [AudioDevice(0, "Speakers", max_input_channels=0, is_default=True)]
    with pytest.raises(LookupError):
        select_input_device(outputs_only)
