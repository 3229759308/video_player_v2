"""Application layer orchestrating media discovery, hot-plug plugins, extraction, and inference."""

from __future__ import annotations

from .extraction_service import (
    BatchExtractionSummary,
    FrameExportResult,
    batch_extract_videos,
    clip_frame_output_path,
    extract_clip_interval,
    save_single_frame,
)
from .inference_service import ClipInferenceService, InferenceStats
from .label_bridge_service import export_frame_with_label_v2
from .library_service import (
    discover_clips,
    discover_model_catalog,
    discover_models,
    group_clips_by_folder,
)
from .plugin_manager import PluginManager
from .settings_service import AppSettings, SettingsService

__all__ = [
    "AppSettings",
    "BatchExtractionSummary",
    "ClipInferenceService",
    "FrameExportResult",
    "InferenceStats",
    "PluginManager",
    "SettingsService",
    "batch_extract_videos",
    "clip_frame_output_path",
    "discover_clips",
    "discover_model_catalog",
    "discover_models",
    "export_frame_with_label_v2",
    "extract_clip_interval",
    "group_clips_by_folder",
    "save_single_frame",
]
