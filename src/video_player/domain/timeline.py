"""Pure timeline, playback clock, FPS, and frame-sampling math."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from itertools import pairwise
from statistics import median


def format_timecode(seconds: float) -> str:
    """Format elapsed seconds as MM:SS.mmm."""
    clamped = max(0.0, float(seconds))
    total_ms = round(clamped * 1000.0)
    minutes, remainder = divmod(total_ms, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{whole_seconds:02d}.{millis:03d}"


def frame_index_at_time(times: Sequence[float], elapsed_seconds: float) -> int:
    """Return the latest frame index whose timestamp <= elapsed_seconds."""
    if not times:
        return 0
    idx = bisect_right(times, elapsed_seconds) - 1
    return max(0, min(len(times) - 1, idx))


def compute_fps(timestamps_ns: Sequence[int]) -> float:
    """Estimate steady-state FPS from median inter-frame nanosecond interval."""
    if len(timestamps_ns) < 2:
        return 0.0
    intervals = [curr - prev for prev, curr in pairwise(timestamps_ns)]
    med = median(intervals)
    return (1e9 / med) if med > 0 else 0.0


def extraction_indices(total_frames: int, interval: int) -> range:
    """Return 0-indexed frame indices sampled every `interval` frames."""
    if interval < 1:
        raise ValueError("抽帧间隔必须至少为 1 帧")
    return range(0, max(0, int(total_frames)), int(interval))
