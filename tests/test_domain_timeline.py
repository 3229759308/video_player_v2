"""Pure unit tests for domain timeline utilities and ExtractionPolicy validation."""

from __future__ import annotations

import pytest

from video_player.domain.models import ExtractionPolicy
from video_player.domain.timeline import (
    compute_fps,
    extraction_indices,
    format_timecode,
    frame_index_at_time,
)


def test_format_timecode() -> None:
    assert format_timecode(0.0) == "00:00.000"
    assert format_timecode(65.25) == "01:05.250"
    assert format_timecode(3661.5) == "61:01.500"
    assert format_timecode(-5.0) == "00:00.000"


def test_frame_index_at_time_bisect() -> None:
    times = (0.0, 0.02, 0.04, 0.06, 0.08)
    assert frame_index_at_time(times, -1.0) == 0
    assert frame_index_at_time(times, 0.0) == 0
    assert frame_index_at_time(times, 0.019) == 0
    assert frame_index_at_time(times, 0.02) == 1
    assert frame_index_at_time(times, 0.055) == 2
    assert frame_index_at_time(times, 9.99) == 4
    assert frame_index_at_time((), 1.0) == 0


def test_compute_fps_uses_median_interval() -> None:
    # 50 FPS = 20ms = 20_000_000 ns with one outlier spike
    ts = [0, 20_000_000, 40_000_000, 60_000_000, 500_000_000, 520_000_000]
    assert compute_fps(ts) == pytest.approx(50.0, rel=1e-4)
    assert compute_fps([100]) == 0.0


def test_extraction_indices_and_policy_validation() -> None:
    assert list(extraction_indices(10, 3)) == [0, 3, 6, 9]
    assert list(extraction_indices(0, 5)) == []
    with pytest.raises(ValueError, match="抽帧间隔"):
        ExtractionPolicy(interval=0)
    with pytest.raises(ValueError, match="导出格式"):
        ExtractionPolicy(image_format="bmp")
    with pytest.raises(ValueError, match="JPG 质量"):
        ExtractionPolicy(image_format="jpg", jpeg_quality=101)
