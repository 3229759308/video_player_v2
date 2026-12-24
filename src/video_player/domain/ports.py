"""Abstract ports decoupling application services from media I/O implementations."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Protocol

import numpy as np

from .models import MediaKind


class CancelToken:
    """Cooperative cancellation flag for background extraction and inference jobs."""

    def __init__(self) -> None:
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


class VideoSource(Protocol):
    """Unified read-only media interface for both Bayer RAW/CSV and standard video files."""

    @property
    def path(self) -> Path: ...

    @property
    def display_name(self) -> str: ...

    @property
    def kind(self) -> MediaKind: ...

    @property
    def signature(self) -> tuple[object, ...]: ...

    @property
    def times(self) -> tuple[float, ...]: ...

    @property
    def fps(self) -> float: ...

    @property
    def skipped_frames(self) -> int: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    def __len__(self) -> int: ...

    def read_frame(self, index: int) -> np.ndarray: ...

    def duplicate(self) -> VideoSource: ...

    def close(self) -> None: ...
