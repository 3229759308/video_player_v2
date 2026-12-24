"""Tests for single-frame save, interval extraction, parallel batch, label_v2 bridge, and CLI."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest

from tests.conftest import create_raw_recording, create_standard_video
from video_player.application.extraction_service import (
    batch_extract_videos,
    extract_clip_interval,
    save_single_frame,
)
from video_player.application.label_bridge_service import export_frame_with_label_v2
from video_player.application.library_service import discover_clips
from video_player.domain.models import Detection, ExtractionPolicy, FramePrediction
from video_player.domain.ports import CancelToken
from video_player.extract_cli import main as extract_cli_main
from video_player.infrastructure.media.factory import open_video_source


def test_single_frame_skip_existing_and_unicode_paths(tmp_path: Path) -> None:
    src_root = tmp_path / "中文录像目录"
    out_root = tmp_path / "中文输出图片"
    rec_dir = create_raw_recording(src_root / "第一局" / "测试clip", num_frames=4)

    with closing(open_video_source(rec_dir)) as src:
        frame = src.read_frame(1)
        res1 = save_single_frame(src, 1, frame, source_root=src_root, output_root=out_root)
        assert res1.written is True
        assert res1.output_path.is_file()
        assert res1.output_path.name == "测试clip_f0000001.png"

        # Second call with overwrite=False skips existing non-empty file
        res2 = save_single_frame(src, 1, frame, source_root=src_root, output_root=out_root)
        assert res2.written is False
        assert res2.output_path == res1.output_path


def test_interval_extraction_and_cancellation(tmp_path: Path) -> None:
    rec_dir = create_raw_recording(tmp_path / "src" / "rec01", num_frames=10)
    out_root = tmp_path / "batch_out"
    token = CancelToken()

    def _cancel_after_two(done: int, _total: int) -> None:
        if done >= 2:
            token.cancel()

    with closing(open_video_source(rec_dir)) as src:
        written, skipped, cancelled = extract_clip_interval(
            src,
            source_root=tmp_path / "src",
            output_root=out_root,
            policy=ExtractionPolicy(interval=2, overwrite=True),
            cancel_token=token,
            progress_cb=_cancel_after_two,
        )
    assert cancelled is True
    assert written == 2
    assert skipped == 0


def test_batch_extract_collision_precheck_and_cli(tmp_path: Path) -> None:
    src_root = tmp_path / "videos"
    create_raw_recording(src_root / "dir_a" / "same_name", num_frames=4)
    create_raw_recording(src_root / "dir_b" / "same_name", num_frames=4)
    create_standard_video(src_root / "dir_c" / "clip.avi", num_frames=6)

    root, clips = discover_clips(src_root)
    assert len(clips) == 3

    # Flat mode must fail collision pre-check BEFORE writing any images
    flat_out = tmp_path / "flat_out"
    with pytest.raises(ValueError, match="输出路径冲突"):
        batch_extract_videos(
            clips,
            source_root=root,
            output_root=flat_out,
            policy=ExtractionPolicy(interval=2, preserve_hierarchy=False),
            workers=2,
        )
    assert not flat_out.exists()

    # Hierarchical CLI run succeeds across both RAW/CSV and AVI
    cli_out = tmp_path / "cli_out"
    exit_code = extract_cli_main(
        ["-i", str(src_root), "-o", str(cli_out), "-s", "2", "-f", "jpg", "-q", "90", "-w", "2"]
    )
    assert exit_code == 0
    exported_jpgs = list(cli_out.rglob("*.jpg"))
    assert len(exported_jpgs) == 2 + 2 + 3


def test_label_tool_v2_bridge_export_schema(tmp_path: Path) -> None:
    rec_dir = create_raw_recording(tmp_path / "src" / "rec_bridge", num_frames=3)
    images_root = tmp_path / "dataset" / "images"
    labels_root = tmp_path / "dataset" / "labels"

    pred = FramePrediction(
        detections=(
            Detection(
                points=((10.0, 10.0), (10.0, 30.0), (30.0, 30.0), (30.0, 10.0)),
                color_id=1,
                class_id=0,
                confidence=0.92,
            ),
            # Shenzhen unknown class 9 must be filtered out on export
            Detection(
                points=((1.0, 1.0), (1.0, 5.0), (5.0, 5.0), (5.0, 1.0)),
                color_id=0,
                class_id=9,
                confidence=0.80,
            ),
        ),
        infer_ms=4.2,
    )

    with closing(open_video_source(rec_dir)) as src:
        img_path, lbl_path = export_frame_with_label_v2(
            src,
            0,
            src.read_frame(0),
            pred,
            source_root=tmp_path / "src",
            images_root=images_root,
            labels_root=labels_root,
            plugin_id="builtin.shenzhen_0526",
        )

    assert img_path.is_file()
    assert lbl_path.is_file()
    data = json.loads(lbl_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["image"]["width"] == 64
    assert data["image"]["height"] == 48
    assert data["reviewed"] is False
    assert len(data["annotations"]) == 1
    assert data["annotations"][0]["preset_id"] == "armor_shenzhen_0526"
    assert data["annotations"][0]["source"] == "model"

    # Same-directory sidecar mode (aligned with /data/workspace/corpus)
    corpus_root = tmp_path / "corpus"
    with closing(open_video_source(rec_dir)) as src:
        img2, lbl2 = export_frame_with_label_v2(
            src,
            0,
            src.read_frame(0),
            pred,
            source_root=tmp_path / "src",
            images_root=corpus_root,
            same_dir_sidecar=True,
            plugin_id="builtin.shenzhen_0526",
        )
    assert lbl2.parent == img2.parent
    assert lbl2.name == f"{img2.name}.json"
    data2 = json.loads(lbl2.read_text(encoding="utf-8"))
    assert data2["image"]["relative_path"] == img2.name
