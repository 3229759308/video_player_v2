"""Pure domain layer: zero Qt, OpenCV, or inference runtime dependencies."""

from .models import (
    DEFAULT_COLOR_NAMES,
    VIDEO_EXTENSIONS,
    Detection,
    ExtractionPolicy,
    FrameMetadata,
    FramePrediction,
    MediaClipInfo,
    MediaKind,
    ModelCatalogEntry,
    OverlayPrimitive,
    PrimitiveKind,
    ShapeKind,
)
from .plugin_api import (
    DetectorPlugin,
    LoadedModelSession,
    ModelProbe,
    ModelSignature,
    PluginLoadRecord,
    PluginManifest,
    PluginRuntimeOptions,
)
from .ports import CancelToken, VideoSource
from .timeline import compute_fps, extraction_indices, format_timecode, frame_index_at_time

__all__ = [
    "DEFAULT_COLOR_NAMES",
    "VIDEO_EXTENSIONS",
    "CancelToken",
    "Detection",
    "DetectorPlugin",
    "ExtractionPolicy",
    "FrameMetadata",
    "FramePrediction",
    "LoadedModelSession",
    "MediaClipInfo",
    "MediaKind",
    "ModelCatalogEntry",
    "ModelProbe",
    "ModelSignature",
    "OverlayPrimitive",
    "PluginLoadRecord",
    "PluginManifest",
    "PluginRuntimeOptions",
    "PrimitiveKind",
    "ShapeKind",
    "VideoSource",
    "compute_fps",
    "extraction_indices",
    "format_timecode",
    "frame_index_at_time",
]
