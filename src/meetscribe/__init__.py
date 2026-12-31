"""MeetScribe: pure-stdlib meeting audio analysis and transcript toolkit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__version__: Final[str] = "0.1.0"
__package_name__: Final[str] = "meetscribe"


@dataclass(frozen=True, slots=True)
class PackageInfo:
    """Static metadata describing the installed MeetScribe distribution."""

    name: str
    version: str
    description: str
    min_python: str = "3.10"

    def to_dict(self) -> dict[str, str]:
        """Serialize package metadata as a JSON-friendly dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "min_python": self.min_python,
        }


PACKAGE_INFO: Final[PackageInfo] = PackageInfo(
    name=__package_name__,
    version=__version__,
    description="Pure-stdlib meeting transcript ingestion, audio analysis, and cleanup toolkit.",
)


def get_version() -> str:
    """Return the semantic version string for MeetScribe."""
    return __version__


__all__ = [
    "PACKAGE_INFO",
    "PackageInfo",
    "__package_name__",
    "__version__",
    "get_version",
]
