"""Headless batch frame extraction CLI (`video-extract`, replacing legacy frame_extractor)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .application.extraction_service import batch_extract_videos
from .application.library_service import discover_clips
from .domain.models import ExtractionPolicy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-extract",
        description="批量从 Bayer RAW/CSV 录像与常见视频 (.mp4/.avi/.mkv/.mov/.webm) 抽取图像帧",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="输入视频文件或包含录像/视频的根目录",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="输出图片目录",
    )
    parser.add_argument(
        "-s",
        "--step",
        type=int,
        default=10,
        help="抽帧间隔（每 N 帧抽 1 帧，默认 10）",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("png", "jpg"),
        default="png",
        help="输出图像格式（默认 png）",
    )
    parser.add_argument(
        "-q",
        "--quality",
        type=int,
        default=95,
        help="JPG 压缩质量 1–100（默认 95）",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="并行处理视频的线程数（默认 4）",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="扁平输出到单一目录（默认保持原目录层级；扁平模式自动进行重名碰撞预检）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的非空目标图片（默认跳过已存在文件）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    source_root, clips = discover_clips(args.input)
    if not clips:
        sys.stderr.write(f"未在 {args.input} 下找到任何 RAW/CSV 录像或常见视频文件。\n")
        return 1

    policy = ExtractionPolicy(
        interval=args.step,
        image_format=args.format,
        jpeg_quality=args.quality,
        overwrite=args.overwrite,
        preserve_hierarchy=not args.flat,
    )

    def _on_progress(done: int, total: int, name: str) -> None:
        sys.stdout.write(f"[{done}/{total}] 已完成：{name}\n")
        sys.stdout.flush()

    summary = batch_extract_videos(
        clips,
        source_root=source_root,
        output_root=args.output,
        policy=policy,
        workers=args.workers,
        progress_cb=_on_progress,
    )
    sys.stdout.write(
        f"批量抽帧完成：视频 {summary.processed_clips}/{summary.total_clips}，"
        f"写入 {summary.written_frames} 帧，跳过 {summary.skipped_frames} 帧。\n"
    )
    if summary.errors:
        for err in summary.errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
