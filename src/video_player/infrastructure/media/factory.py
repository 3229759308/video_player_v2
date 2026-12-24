"""Factory instantiating the appropriate VideoSource from a folder or file path."""

from __future__ import annotations

from pathlib import Path

from ...domain.models import VIDEO_EXTENSIONS
from ...domain.ports import VideoSource
from .raw_csv_source import RawCsvVideoSource, recording_folder
from .standard_video_source import StandardVideoSource


def open_video_source(path: Path) -> VideoSource:
    """Open either a paired RAW/CSV recording or a standard video file."""
    resolved = path.expanduser().resolve(strict=True)
    if resolved.is_file() and resolved.suffix.lower() in VIDEO_EXTENSIONS:
        return StandardVideoSource(resolved)

    folder = recording_folder(resolved)
    if (folder / "record.csv").is_file() and (folder / "record.raw").is_file():
        return RawCsvVideoSource(folder)

    raise ValueError(f"不支持的录像或视频路径：{resolved}")
