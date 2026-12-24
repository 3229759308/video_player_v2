"""Tests for Bayer RAW/CSV and standard video sources + library discovery."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from tests.conftest import create_raw_recording, create_standard_video

from video_player.application.library_service import discover_clips, group_clips_by_folder
from video_player.domain.models import MediaKind
from video_player.infrastructure.media.factory import open_video_source


def test_raw_csv_source_read_duplicate_and_truncated_tail(tmp_path: Path) -> None:
    rec_dir = create_raw_recording(
        tmp_path / "match_a" / "clip_01",
        num_frames=8,
        width=64,
        height=48,
        truncate_tail=2,
        fps=50.0,
    )
    with closing(open_video_source(rec_dir)) as src:
        assert src.kind == MediaKind.RAW_CSV
        assert len(src) == 6
        assert src.skipped_frames == 2
        assert src.width == 64
        assert src.height == 48
        assert src.fps == pytest.approx(50.0, rel=1e-3)

        f0 = src.read_frame(0)
        f5 = src.read_frame(5)
        assert f0.shape == (48, 64, 3)
        assert f5.shape == (48, 64, 3)
        assert not (f0 == f5).all()

        with closing(src.duplicate()) as dup:
            assert len(dup) == 6
            assert (dup.read_frame(2) == src.read_frame(2)).all()


def test_standard_video_source_and_mixed_discovery(tmp_path: Path) -> None:
    create_raw_recording(tmp_path / "group_a" / "raw_clip", num_frames=4)
    avi_path = create_standard_video(tmp_path / "group_b" / "demo.avi", num_frames=6)

    root, clips = discover_clips(tmp_path)
    assert root == tmp_path.resolve()
    assert len(clips) == 2
    kinds = {c.kind for c in clips}
    assert kinds == {MediaKind.RAW_CSV, MediaKind.STANDARD_VIDEO}

    groups = group_clips_by_folder(clips)
    assert len(groups) == 2

    with closing(open_video_source(avi_path)) as vid:
        assert vid.kind == MediaKind.STANDARD_VIDEO
        assert len(vid) == 6
        frame = vid.read_frame(3)
        assert frame.shape == (48, 64, 3)
        with closing(vid.duplicate()) as dup:
            assert dup.read_frame(0).shape == (48, 64, 3)
