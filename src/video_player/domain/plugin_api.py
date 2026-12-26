"""Stable hot-pluggable detector plugin contract (zero Qt/OpenCV/runtime dependencies)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .models import FramePrediction


@dataclass(frozen=True, slots=True)
class ModelSignature:
    """File-stat fingerprint invalidating stale cached detections when a model is overwritten."""

    path: Path
    size_bytes: int
    mtime_ns: int
    companion_size_bytes: int = 0
    companion_mtime_ns: int = 0

    @classmethod
    def from_path(cls, model_path: Path) -> ModelSignature:
        resolved = model_path.expanduser().resolve(strict=True)
        st = resolved.stat()
        bin_size = 0
        bin_mtime = 0
        if resolved.suffix.lower() == ".xml":
            companion = resolved.with_suffix(".bin")
            if companion.is_file():
                cst = companion.stat()
                bin_size = int(cst.st_size)
                bin_mtime = int(cst.st_mtime_ns)
        return cls(
            path=resolved,
            size_bytes=int(st.st_size),
            mtime_ns=int(st.st_mtime_ns),
            companion_size_bytes=bin_size,
            companion_mtime_ns=bin_mtime,
        )


@dataclass(frozen=True, slots=True)
class ModelProbe:
    """Lightweight structural probe of a model's I/O shapes & metadata for automatic plugin routing."""

    extension: str
    input_shapes: tuple[tuple[int | str | None, ...], ...] = ()
    output_shapes: tuple[tuple[int | str | None, ...], ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PluginManifest:
    """Metadata describing a hot-pluggable detector plugin."""

    plugin_id: str
    display_name: str
    version: str = "1.0.0"
    supported_extensions: tuple[str, ...] = (".onnx", ".xml")
    priority: int = 100
    description: str = ""


@dataclass(frozen=True, slots=True)
class PluginRuntimeOptions:
    """Runtime execution preferences passed from the player into plugin.load()."""

    backend_preference: str = "auto"  # auto | openvino | onnxruntime
    providers: tuple[str, ...] = (
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    )
    cpu_threads: int = 2
    thread_spinning: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PluginLoadRecord:
    """Diagnostic record for every discovered plugin (healthy or failed in isolation)."""

    plugin_id: str
    display_name: str
    source: str  # "builtin" | "directory:<path>" | "entry_point:<name>"
    loaded: bool
    version: str = ""
    extensions: tuple[str, ...] = ()
    description: str = ""
    error: str = ""


class LoadedModelSession(Protocol):
    """Active model session executing per-frame inference and releasing resources on close()."""

    @property
    def backend_name(self) -> str: ...

    @property
    def class_names(self) -> tuple[str, ...]: ...

    @property
    def color_names(self) -> tuple[str, ...]: ...

    def predict(
        self,
        frame_bgr: np.ndarray,
        *,
        conf_thres: float,
        iou_thres: float,
    ) -> FramePrediction: ...

    def close(self) -> None: ...


class DetectorPlugin(Protocol):
    """Contract implemented by every built-in and hot-plugged drop-in detector plugin."""

    manifest: PluginManifest

    def can_handle(self, model_path: Path, probe: ModelProbe | None = None) -> bool: ...

    def load(self, model_path: Path, options: PluginRuntimeOptions) -> LoadedModelSession: ...
