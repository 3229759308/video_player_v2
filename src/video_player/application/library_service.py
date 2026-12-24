"""Media library & model discovery services with symlink-escape protection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from ..domain.models import VIDEO_EXTENSIONS, MediaClipInfo, MediaKind
from ..infrastructure.media.raw_csv_source import recording_folder


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except OSError:
        return False


def discover_clips(source: Path) -> tuple[Path, list[MediaClipInfo]]:
    """Discover both Bayer RAW/CSV recordings and standard videos under a file or directory.

    Returns ``(source_root, clips)`` sorted deterministically by relative path.
    """
    raw_path = source.expanduser().resolve(strict=True)

    # Single standard video file
    if raw_path.is_file() and raw_path.suffix.lower() in VIDEO_EXTENSIONS:
        root = raw_path.parent
        clip = MediaClipInfo(
            path=raw_path,
            relative_path=Path(raw_path.name),
            display_name=raw_path.stem,
            kind=MediaKind.STANDARD_VIDEO,
        )
        return root, [clip]

    root = recording_folder(raw_path)
    if not root.is_dir():
        raise ValueError(f"录像或视频目录不存在：{root}")

    clips: list[MediaClipInfo] = []
    seen_paths: set[Path] = set()

    # 1. Paired Bayer RAW/CSV recordings (including root itself if it is one)
    for csv_file in root.rglob("record.csv"):
        if not csv_file.is_file() or not csv_file.with_suffix(".raw").is_file():
            continue
        folder = csv_file.parent.resolve()
        if not _is_within_root(folder, root) or folder in seen_paths:
            continue
        seen_paths.add(folder)
        rel = folder.relative_to(root)
        clips.append(
            MediaClipInfo(
                path=folder,
                relative_path=rel if rel.parts else Path(folder.name),
                display_name=folder.name,
                kind=MediaKind.RAW_CSV,
            )
        )

    # 2. Standard video files (.mp4, .avi, .mkv, .mov, .webm, .m4v)
    for item in root.rglob("*"):
        if not item.is_file() or item.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        resolved = item.resolve()
        if not _is_within_root(resolved, root) or resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        rel = resolved.relative_to(root)
        clips.append(
            MediaClipInfo(
                path=resolved,
                relative_path=rel,
                display_name=resolved.stem,
                kind=MediaKind.STANDARD_VIDEO,
            )
        )

    clips.sort(key=lambda c: (c.relative_path.as_posix().lower(), c.path.as_posix().lower()))
    return root, clips


def group_clips_by_folder(
    clips: Sequence[MediaClipInfo],
) -> list[tuple[Path, list[MediaClipInfo]]]:
    """Group clips by their parent folder for folder-level navigation (Shift+W / Shift+S)."""
    grouped: dict[Path, list[MediaClipInfo]] = defaultdict(list)
    for clip in clips:
        parent = clip.relative_path.parent
        grouped[parent].append(clip)
    return sorted(grouped.items(), key=lambda kv: kv[0].as_posix().lower())


def discover_models(
    model_dirs: Sequence[Path],
    *,
    extra_models: Iterable[Path] = (),
    supported_extensions: frozenset[str] | set[str] | None = None,
) -> list[Path]:
    """Discover candidate model files across configured scan roots and explicit selections."""
    exts = (
        {ext.lower() for ext in supported_extensions}
        if supported_extensions is not None
        else {".onnx", ".xml"}
    )
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        try:
            resolved = candidate.expanduser().resolve(strict=True)
        except OSError:
            return
        if not resolved.is_file() or resolved.suffix.lower() not in exts:
            return
        if resolved not in seen:
            seen.add(resolved)
            found.append(resolved)

    for extra in extra_models:
        _add(extra)

    for directory in model_dirs:
        root = directory.expanduser()
        if not root.is_dir():
            continue
        for item in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
            if item.is_file() and item.suffix.lower() in exts:
                _add(item)

    return found
