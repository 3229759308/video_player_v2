"""Pure domain entities for media clips, detections, overlays, and extraction policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".webm", ".mp4", ".mov", ".avi", ".mkv", ".m4v"})

DEFAULT_COLOR_NAMES: tuple[str, ...] = ("蓝", "红", "暗", "混色")


class MediaKind(StrEnum):
    """Supported recording/video formats unified behind VideoSource."""

    RAW_CSV = "raw_csv"
    STANDARD_VIDEO = "standard_video"


class ShapeKind(StrEnum):
    """Detection geometry kind rendered by the canvas overlay."""

    QUAD = "quad"
    BBOX = "bbox"


class PrimitiveKind(StrEnum):
    """Optional extra visual primitives emitted by advanced plugins (PnP, aimpoints, tracks)."""

    POINT = "point"
    LINE = "line"
    POLYGON = "polygon"
    TEXT = "text"


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    """Indexed metadata for one frame of a Bayer RAW/CSV recording."""

    offset: int
    size: int
    width: int
    height: int
    color_code: int
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class MediaClipInfo:
    """Lightweight clip descriptor discovered in a library folder tree."""

    path: Path
    relative_path: Path
    display_name: str
    kind: MediaKind


@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    """Discovered model weight with optional release manifest metadata for UI display & sorting."""

    path: Path
    display_name: str
    group: str = ""
    is_release: bool = False
    recommended: bool = False
    tier: str = ""
    release_id: str = ""
    tooltip: str = ""


@dataclass(frozen=True, slots=True)
class Detection:
    """Single predicted target in original image pixel coordinates."""

    points: tuple[tuple[float, float], ...]
    color_id: int
    class_id: int
    confidence: float
    shape: ShapeKind = ShapeKind.QUAD
    label_override: str = ""
    track_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OverlayPrimitive:
    """Custom plugin-defined drawing primitive in original image pixel coordinates."""

    kind: PrimitiveKind
    points: tuple[tuple[float, float], ...]
    color_hex: str = "#39C5BB"
    text: str = ""
    thickness: float = 2.0


@dataclass(frozen=True, slots=True)
class FramePrediction:
    """Full per-frame model output including inference latency and optional custom overlays."""

    detections: tuple[Detection, ...] = ()
    infer_ms: float = 0.0
    primitives: tuple[OverlayPrimitive, ...] = ()


@dataclass(frozen=True, slots=True)
class ExtractionPolicy:
    """Configuration for frame extraction (single clip or multi-video batch)."""

    interval: int = 10
    image_format: str = "png"  # "png" | "jpg"
    jpeg_quality: int = 95
    overwrite: bool = False
    preserve_hierarchy: bool = True

    def __post_init__(self) -> None:
        if self.interval < 1:
            raise ValueError("抽帧间隔必须大于等于 1")
        if self.image_format not in ("png", "jpg"):
            raise ValueError("导出格式仅支持 png 或 jpg")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError("JPG 质量必须在 1–100 之间")
