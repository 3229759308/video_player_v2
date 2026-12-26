"""Shared runtime session selector used by built-in and drop-in plugins."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from ...domain.plugin_api import PluginRuntimeOptions
from ...infrastructure.runtime.openvino_session import OpenVINORuntimeSession
from ...infrastructure.runtime.ort_session import OnnxRuntimeSession


class TensorRuntimeSession(Protocol):
    """Minimal tensor execution interface satisfied by OpenVINO and ONNX Runtime wrappers."""

    input_shape: tuple[int, ...]
    input_hw: tuple[int, int]
    backend_name: str
    metadata: dict[str, str]

    def run(self, blob: np.ndarray) -> np.ndarray: ...

    def close(self) -> None: ...


def open_runtime_session(
    model_path: Path,
    options: PluginRuntimeOptions,
) -> TensorRuntimeSession:
    """Instantiate OpenVINO or ONNX Runtime according to file extension and user preference."""
    resolved = model_path.expanduser().resolve(strict=True)
    ext = resolved.suffix.lower()
    pref = options.backend_preference.strip().lower()

    if ext == ".xml":
        if pref == "onnxruntime":
            raise ValueError(
                "OpenVINO IR (.xml) 仅支持 OpenVINO CPU；"
                "如需使用 NVIDIA CUDA GPU 加速，请选择同名 .onnx 模型"
            )
        return OpenVINORuntimeSession(resolved, cpu_threads=options.cpu_threads)

    if ext == ".onnx":
        if pref == "openvino":
            return OpenVINORuntimeSession(resolved, cpu_threads=options.cpu_threads)
        if pref == "onnxruntime":
            return OnnxRuntimeSession(
                resolved,
                providers=options.providers,
                cpu_threads=options.cpu_threads,
                thread_spinning=options.thread_spinning,
            )
        # Auto mode: prefer ONNX Runtime for .onnx (preserves GPU & ONNX metadata), fall back to OV
        try:
            return OnnxRuntimeSession(
                resolved,
                providers=options.providers,
                cpu_threads=options.cpu_threads,
                thread_spinning=options.thread_spinning,
            )
        except ImportError:
            return OpenVINORuntimeSession(resolved, cpu_threads=options.cpu_threads)

    raise ValueError(f"内置运行时不支持的模型扩展名：{ext}")


def parse_name_list_metadata(
    metadata: dict[str, str],
    key: str,
    fallback: tuple[str, ...],
) -> tuple[str, ...]:
    """Parse JSON list/dict or comma-separated label names from model metadata."""
    raw = metadata.get(key)
    if not raw:
        return fallback
    text = raw.strip()
    if not text:
        return fallback
    with contextlib.suppress(json.JSONDecodeError, ValueError):
        parsed = json.loads(text)
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed) and parsed:
            return tuple(parsed)
        if isinstance(parsed, dict) and parsed:
            ordered = [str(v) for _, v in sorted(parsed.items(), key=lambda kv: int(kv[0]))]
            if ordered:
                return tuple(ordered)
    items = tuple(part.strip() for part in text.split(",") if part.strip())
    return items or fallback
