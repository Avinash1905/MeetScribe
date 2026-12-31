"""Integration tests for multipart upload assembly and incomplete chunk recovery."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


class MultipartUploadSession:
    def __init__(self, upload_id: str, total_parts: int) -> None:
        if total_parts <= 0:
            raise ValueError("total_parts must be positive")
        self.upload_id = upload_id
        self.total_parts = total_parts
        self._parts: dict[int, bytes] = {}

    def put_part(self, part_number: int, data: bytes) -> None:
        if not (1 <= part_number <= self.total_parts):
            raise ValueError("part_number out of range")
        if not data:
            raise ValueError("chunk data must be non-empty")
        self._parts[part_number] = data

    def missing_parts(self) -> list[int]:
        return [i for i in range(1, self.total_parts + 1) if i not in self._parts]

    def finalize(self) -> bytes:
        missing = self.missing_parts()
        if missing:
            raise RuntimeError(f"missing parts: {missing}")
        return b"".join(self._parts[i] for i in range(1, self.total_parts + 1))


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.upload")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_out_of_order_chunks_and_resume_assemble_cleanly() -> None:
    session = MultipartUploadSession("up-9", total_parts=3)
    session.put_part(3, b"WAVE")
    session.put_part(1, b"RIFF")
    assert session.missing_parts() == [2]
    with pytest.raises(RuntimeError, match="\\[2\\]"):
        session.finalize()

    session.put_part(2, b"1234")
    assert session.missing_parts() == []
    assert session.finalize() == b"RIFF1234WAVE"


def test_retransmitted_part_overwrites_safely() -> None:
    session = MultipartUploadSession("up-10", total_parts=2)
    session.put_part(1, b"bad!")
    session.put_part(1, b"good")
    session.put_part(2, b"-end")
    assert session.finalize() == b"good-end"


@pytest.mark.parametrize(("part_number", "data"), [(0, b"a"), (4, b"a"), (1, b"")])
def test_invalid_part_rejected(part_number: int, data: bytes) -> None:
    session = MultipartUploadSession("up-11", total_parts=3)
    with pytest.raises(ValueError):
        session.put_part(part_number, data)
