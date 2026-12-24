"""Single-frame, interval single-clip, and multi-video parallel batch extraction services."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from ..domain.models import ExtractionPolicy, MediaClipInfo, MediaKind
from ..domain.ports import CancelToken, VideoSource
from ..domain.timeline import extraction_indices
from ..infrastructure.media.factory import open_video_source
from ..infrastructure.platform.atomic_image_io import write_image_atomic


@dataclass(frozen=True, slots=True)
class FrameExportResult:
    """Result of saving a single video frame."""

    output_path: Path
    written: bool


@dataclass(frozen=True, slots=True)
class BatchExtractionSummary:
    """Aggregate summary of a multi-video batch extraction run."""

    total_clips: int
    processed_clips: int
    written_frames: int
    skipped_frames: int
    cancelled: bool
    errors: tuple[str, ...] = ()


def clip_frame_output_path(
    clip_path: Path,
    clip_name: str,
    clip_kind: MediaKind,
    frame_index: int,
    source_root: Path | None,
    output_root: Path,
    policy: ExtractionPolicy,
) -> Path:
    """Compute canonical output path matching legacy `<clip>_f0000000.png` convention."""
    out_root = output_root.expanduser().resolve()
    ext = "jpg" if policy.image_format == "jpg" else "png"
    filename = f"{clip_name}_f{frame_index:07d}.{ext}"

    if not policy.preserve_hierarchy:
        return out_root / filename

    resolved_clip = clip_path.expanduser().resolve()
    if source_root is not None:
        resolved_root = source_root.expanduser().resolve()
        try:
            rel = resolved_clip.relative_to(resolved_root)
        except ValueError:
            rel = Path(clip_name)
    else:
        rel = Path(clip_name)

    if clip_kind == MediaKind.STANDARD_VIDEO:
        subdir = rel.with_suffix("")
    else:
        subdir = rel if rel.parts else Path(clip_name)

    return out_root / subdir / filename


def save_single_frame(
    source: VideoSource,
    frame_index: int,
    frame_bgr: np.ndarray,
    *,
    source_root: Path | None,
    output_root: Path,
    policy: ExtractionPolicy | None = None,
) -> FrameExportResult:
    """Save one un-overlaid, un-exposed raw BGR frame (skipping existing non-empty by default)."""
    active_policy = policy or ExtractionPolicy(interval=1, overwrite=False)
    target = clip_frame_output_path(
        source.path,
        source.display_name,
        source.kind,
        frame_index,
        source_root,
        output_root,
        active_policy,
    )
    path, written = write_image_atomic(
        target,
        frame_bgr,
        image_format=active_policy.image_format,
        jpeg_quality=active_policy.jpeg_quality,
        overwrite=active_policy.overwrite,
    )
    return FrameExportResult(output_path=path, written=written)


def extract_clip_interval(
    source: VideoSource,
    *,
    source_root: Path | None,
    output_root: Path,
    policy: ExtractionPolicy,
    cancel_token: CancelToken | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[int, int, bool]:
    """Extract evenly spaced frames from one clip; returns ``(written, skipped, cancelled)``."""
    indices = extraction_indices(len(source), policy.interval)
    total = len(indices)
    written = 0
    skipped = 0
    cancelled = False

    with closing(source.duplicate()) as reader:
        for done, frame_idx in enumerate(indices, start=1):
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                break
            frame = reader.read_frame(frame_idx)
            res = save_single_frame(
                reader,
                frame_idx,
                frame,
                source_root=source_root,
                output_root=output_root,
                policy=policy,
            )
            if res.written:
                written += 1
            else:
                skipped += 1
            if progress_cb is not None:
                progress_cb(done, total)

    return written, skipped, cancelled


def check_batch_collisions(
    clips: Sequence[MediaClipInfo],
    *,
    source_root: Path | None,
    output_root: Path,
    policy: ExtractionPolicy,
) -> list[str]:
    """Detect destination filename collisions BEFORE writing any files (frame_extractor parity)."""
    seen: dict[Path, MediaClipInfo] = {}
    collisions: list[str] = []
    for clip in clips:
        sample_target = clip_frame_output_path(
            clip.path,
            clip.display_name,
            clip.kind,
            0,
            source_root,
            output_root,
            policy,
        )
        prev = seen.get(sample_target)
        if prev is not None:
            collisions.append(
                f"输出路径冲突：{prev.relative_path.as_posix()} 与 {clip.relative_path.as_posix()} "
                f"都会写入 {sample_target.name}"
            )
        else:
            seen[sample_target] = clip
    return collisions


def batch_extract_videos(
    clips: Sequence[MediaClipInfo],
    *,
    source_root: Path | None,
    output_root: Path,
    policy: ExtractionPolicy,
    workers: int = 4,
    cancel_token: CancelToken | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> BatchExtractionSummary:
    """Extract frames across multiple RAW/CSV or standard videos in parallel with collision check."""
    if not clips:
        return BatchExtractionSummary(0, 0, 0, 0, False, ())

    collisions = check_batch_collisions(
        clips,
        source_root=source_root,
        output_root=output_root,
        policy=policy,
    )
    if collisions:
        raise ValueError("\n".join(collisions))

    total_clips = len(clips)
    lock = Lock()
    processed = 0
    written_total = 0
    skipped_total = 0
    errors: list[str] = []

    def _run_one(clip: MediaClipInfo) -> tuple[int, int, str]:
        if cancel_token is not None and cancel_token.is_cancelled:
            return 0, 0, clip.display_name
        with closing(open_video_source(clip.path)) as src:
            w, s, _ = extract_clip_interval(
                src,
                source_root=source_root,
                output_root=output_root,
                policy=policy,
                cancel_token=cancel_token,
            )
            return w, s, clip.display_name

    max_workers = max(1, min(int(workers), total_clips))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one, clip): clip for clip in clips}
        for fut in as_completed(future_map):
            clip = future_map[fut]
            try:
                w, s, label = fut.result()
                with lock:
                    written_total += w
                    skipped_total += s
                    processed += 1
                    cur = processed
            except Exception as exc:
                label = clip.display_name
                with lock:
                    errors.append(f"{clip.relative_path.as_posix()}: {exc}")
                    processed += 1
                    cur = processed
            if progress_cb is not None:
                progress_cb(cur, total_clips, label)

    cancelled = bool(cancel_token is not None and cancel_token.is_cancelled)
    return BatchExtractionSummary(
        total_clips=total_clips,
        processed_clips=processed,
        written_frames=written_total,
        skipped_frames=skipped_total,
        cancelled=cancelled,
        errors=tuple(errors),
    )
