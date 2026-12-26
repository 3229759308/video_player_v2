"""Media library & model discovery services with symlink-escape protection."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..domain.models import VIDEO_EXTENSIONS, MediaClipInfo, MediaKind, ModelCatalogEntry
from ..infrastructure.media.raw_csv_source import recording_folder

_RELEASE_TIER_LABELS: dict[str, str] = {
    "primary_accuracy": "主力精度",
    "high_speed": "极速",
}


def _ext_priority(path: Path, *, prefer_cuda: bool = False) -> int:
    suffix = path.suffix.lower()
    if prefer_cuda:
        if suffix == ".onnx":
            return 0
        if suffix == ".xml":
            return 1
        return 2
    if suffix == ".xml":
        return 0
    if suffix == ".onnx":
        return 1
    return 2


def _load_release_manifest_index(
    directory: Path,
) -> tuple[str, dict[str, tuple[int, dict[str, Any]]]]:
    """Read optional `release_manifest.json` in a model directory, indexing entries by filename."""
    manifest_path = directory / "release_manifest.json"
    if not manifest_path.is_file():
        return "", {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return "", {}
    if not isinstance(raw, dict):
        return "", {}

    release_id = str(raw.get("release_id") or "").strip()
    models = raw.get("models")
    if not isinstance(models, list):
        return release_id, {}

    by_filename: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, item in enumerate(models):
        if not isinstance(item, dict):
            continue
        files = item.get("files")
        if isinstance(files, dict):
            for file_meta in files.values():
                if isinstance(file_meta, dict):
                    fname = str(file_meta.get("filename") or "").strip()
                    if fname:
                        by_filename[fname] = (idx, item)
        rel_name = str(item.get("release_name") or "").strip()
        if rel_name:
            for ext in (".xml", ".onnx"):
                by_filename.setdefault(f"{rel_name}{ext}", (idx, item))
    return release_id, by_filename


def _format_release_entry(
    resolved: Path,
    *,
    release_id: str,
    meta: dict[str, Any] | None,
    prefer_cuda: bool = False,
    is_primary_recommended: bool = False,
) -> ModelCatalogEntry:
    if meta is None:
        return ModelCatalogEntry(
            path=resolved,
            display_name=f"[Release] {resolved.name}",
            group="releases",
            is_release=True,
            release_id=release_id,
            tooltip=f"Release 目录模型\n路径：{resolved}",
        )

    tier_raw = str(meta.get("tier") or "").strip()
    tier_label = _RELEASE_TIER_LABELS.get(tier_raw, tier_raw)
    recommended_flag = bool(meta.get("recommended_default", False))
    prefix = "★ " if is_primary_recommended else ""
    tag = f"Release·{tier_label}" if tier_label else "Release"
    display_name = f"{prefix}[{tag}] {resolved.name}"

    lines: list[str] = []
    header_parts = [p for p in (release_id, tier_label) if p]
    if recommended_flag:
        header_parts.append("推荐默认")
    if header_parts:
        lines.append("Release：" + " · ".join(header_parts))
    if prefer_cuda and resolved.suffix.lower() == ".onnx":
        lines.append("推荐后端：ONNX Runtime (NVIDIA CUDA GPU)")

    backbone = str(meta.get("backbone") or "").strip()
    quant = str(meta.get("quantization") or "").strip()
    if backbone or quant:
        lines.append("架构：" + " · ".join(p for p in (backbone, quant) if p))

    bench = meta.get("openvino_benchmark")
    if isinstance(bench, dict):
        mean_ms = bench.get("mean_ms")
        fps = bench.get("fps")
        if isinstance(mean_ms, int | float) and isinstance(fps, int | float):
            lines.append(f"OpenVINO CPU：{mean_ms:.2f} ms ({fps:.1f} FPS)")

    val_metrics = meta.get("validation_metrics")
    if isinstance(val_metrics, dict):
        chosen_th = "0.70" if "0.70" in val_metrics else next(iter(val_metrics), "")
        metric = val_metrics.get(chosen_th)
        if isinstance(metric, dict):
            f1 = metric.get("f1")
            err = metric.get("corner_mean_orig_px")
            p95 = metric.get("corner_p95_orig_px")
            parts: list[str] = []
            if isinstance(f1, int | float):
                parts.append(f"F1 {f1 * 100:.2f}%")
            if isinstance(err, int | float):
                parts.append(f"角点均值 {err:.2f} px")
            if isinstance(p95, int | float):
                parts.append(f"P95 {p95:.2f} px")
            if parts:
                lines.append(f"Val@{chosen_th}：" + " · ".join(parts))

    lines.append(f"路径：{resolved}")
    return ModelCatalogEntry(
        path=resolved,
        display_name=display_name,
        group="releases",
        is_release=True,
        recommended=is_primary_recommended,
        tier=tier_raw,
        release_id=release_id,
        tooltip="\n".join(lines),
    )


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


def discover_model_catalog(
    model_dirs: Sequence[Path],
    *,
    extra_models: Iterable[Path] = (),
    supported_extensions: frozenset[str] | set[str] | None = None,
    prefer_cuda: bool = False,
) -> list[ModelCatalogEntry]:
    """Discover models with release-manifest metadata, grouping, and recommended-first ordering."""
    exts = (
        {ext.lower() for ext in supported_extensions}
        if supported_extensions is not None
        else {".onnx", ".xml"}
    )
    entries: list[ModelCatalogEntry] = []
    seen: set[Path] = set()

    for directory in model_dirs:
        root = directory.expanduser()
        if not root.is_dir():
            continue
        release_id, manifest_idx = _load_release_manifest_index(root)
        is_release_dir = bool(manifest_idx) or root.name.lower() == "releases"
        group_name = root.name

        raw_files: list[Path] = []
        for item in root.rglob("*"):
            if not item.is_file() or item.suffix.lower() not in exts:
                continue
            try:
                resolved = item.resolve(strict=True)
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            raw_files.append(resolved)

        if is_release_dir:

            def _release_sort_key(
                p: Path,
                index: dict[str, tuple[int, dict[str, Any]]] = manifest_idx,
            ) -> tuple[int, int, int, str]:
                hit = index.get(p.name)
                if hit is not None:
                    idx, meta = hit
                    rec_rank = 0 if bool(meta.get("recommended_default", False)) else 1
                    return (
                        rec_rank,
                        idx,
                        _ext_priority(p, prefer_cuda=prefer_cuda),
                        p.name.lower(),
                    )
                return (2, 0, _ext_priority(p, prefer_cuda=prefer_cuda), p.name.lower())

            starred_manifest_indices: set[int] = set()
            for resolved in sorted(raw_files, key=_release_sort_key):
                hit = manifest_idx.get(resolved.name)
                meta = hit[1] if hit is not None else None
                is_primary_recommended = False
                if hit is not None and bool(hit[1].get("recommended_default", False)):
                    manifest_item_idx = hit[0]
                    if manifest_item_idx not in starred_manifest_indices:
                        starred_manifest_indices.add(manifest_item_idx)
                        is_primary_recommended = True
                entries.append(
                    _format_release_entry(
                        resolved,
                        release_id=release_id,
                        meta=meta,
                        prefer_cuda=prefer_cuda,
                        is_primary_recommended=is_primary_recommended,
                    )
                )
        else:

            def _dir_sort_key(p: Path) -> tuple[str, int, str]:
                return (
                    p.stem.lower(),
                    _ext_priority(p, prefer_cuda=prefer_cuda),
                    p.name.lower(),
                )

            for resolved in sorted(raw_files, key=_dir_sort_key):
                display = f"[{group_name}] {resolved.name}" if group_name else resolved.name
                entries.append(
                    ModelCatalogEntry(
                        path=resolved,
                        display_name=display,
                        group=group_name,
                        tooltip=f"路径：{resolved}",
                    )
                )

    for extra in extra_models:
        try:
            resolved = extra.expanduser().resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_file() or resolved.suffix.lower() not in exts or resolved in seen:
            continue
        seen.add(resolved)
        entries.append(
            ModelCatalogEntry(
                path=resolved,
                display_name=resolved.name,
                group=resolved.parent.name,
                tooltip=f"路径：{resolved}",
            )
        )

    return entries


def discover_models(
    model_dirs: Sequence[Path],
    *,
    extra_models: Iterable[Path] = (),
    supported_extensions: frozenset[str] | set[str] | None = None,
    prefer_cuda: bool = False,
) -> list[Path]:
    """Discover candidate model files across configured scan roots and explicit selections."""
    return [
        entry.path
        for entry in discover_model_catalog(
            model_dirs,
            extra_models=extra_models,
            supported_extensions=supported_extensions,
            prefer_cuda=prefer_cuda,
        )
    ]
