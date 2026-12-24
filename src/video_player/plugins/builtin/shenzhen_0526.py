"""Built-in plugin for legacy Shenzhen-0526 `[1, N, 22]` 4-corner armor models."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from ...domain.models import DEFAULT_COLOR_NAMES, Detection, FramePrediction, ShapeKind
from ...domain.plugin_api import (
    LoadedModelSession,
    ModelProbe,
    PluginManifest,
    PluginRuntimeOptions,
)
from ...infrastructure.runtime.nms import nms_quads
from ...infrastructure.runtime.preprocess import prepare_blob
from .runtime_factory import TensorRuntimeSession, open_runtime_session

SHENZHEN_CLASS_NAMES: tuple[str, ...] = (
    "哨兵",
    "英雄",
    "工程",
    "3 号步兵",
    "4 号步兵",
    "5 号步兵",
    "前哨站",
    "基地小装甲",
    "基地大装甲",
    "未知",
)
_COLOR_PRIORITY: tuple[int, ...] = (1, 0, 2, 3)
_CLASS_PRIORITY: tuple[int, ...] = (1, 2, 3, 4, 5, 0, 6, 7, 8)
_UNKNOWN_CLASS_ID = 9


class _Shenzhen0526Session:
    def __init__(self, runtime: TensorRuntimeSession) -> None:
        self._runtime = runtime

    @property
    def backend_name(self) -> str:
        return self._runtime.backend_name

    @property
    def class_names(self) -> tuple[str, ...]:
        return SHENZHEN_CLASS_NAMES

    @property
    def color_names(self) -> tuple[str, ...]:
        return DEFAULT_COLOR_NAMES

    def predict(
        self,
        frame_bgr: np.ndarray,
        *,
        conf_thres: float,
        iou_thres: float,
    ) -> FramePrediction:
        t0 = perf_counter()
        blob, meta = prepare_blob(
            frame_bgr,
            self._runtime.input_hw,
            mode="top_left",
            rgb=True,
            normalize=True,
            pad_value=0,
        )
        raw = self._runtime.run(blob)
        infer_ms = (perf_counter() - t0) * 1000.0

        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != 22:
            raise ValueError(f"模型输出应为 1 × N × 22，实际为 {raw.shape}")

        rows = raw[0]
        scores = 1.0 / (1.0 + np.exp(-np.clip(rows[:, 8], -80.0, 80.0)))
        valid = np.isfinite(rows).all(axis=1) & (scores > conf_thres)
        if not valid.any():
            return FramePrediction(detections=(), infer_ms=infer_ms)

        rows = rows[valid]
        scores = scores[valid]
        pts_in = rows[:, :8].reshape(-1, 4, 2)
        sizes = pts_in.max(axis=1) - pts_in.min(axis=1)
        pos_valid = np.isfinite(sizes).all(axis=1) & (sizes > 0.0).all(axis=1)
        if not pos_valid.any():
            return FramePrediction(detections=(), infer_ms=infer_ms)

        rows = rows[pos_valid]
        scores = scores[pos_valid]
        pts_in = pts_in[pos_valid]
        kept = nms_quads(pts_in, scores, iou_threshold=iou_thres, group_keys=None)

        detections: list[Detection] = []
        for idx in kept:
            row = rows[idx]
            colors = row[9:13]
            classes = row[13:22]
            color_id = _COLOR_PRIORITY[int(np.argmax(colors[list(_COLOR_PRIORITY)]))]
            class_id = _CLASS_PRIORITY[int(np.argmax(classes[list(_CLASS_PRIORITY)]))]
            if classes[class_id] <= 0.0:
                class_id = _UNKNOWN_CLASS_ID
            pts_orig = meta.input_to_orig_points(pts_in[idx])
            detections.append(
                Detection(
                    points=tuple((float(x), float(y)) for x, y in pts_orig),
                    color_id=int(color_id),
                    class_id=int(class_id),
                    confidence=min(max(float(scores[idx]), 0.0), 1.0),
                    shape=ShapeKind.QUAD,
                )
            )
        return FramePrediction(detections=tuple(detections), infer_ms=infer_ms)

    def close(self) -> None:
        self._runtime.close()


class Shenzhen0526Plugin:
    """Detector plugin for legacy Shenzhen-0526 `[1, N, 22]` models."""

    manifest = PluginManifest(
        plugin_id="builtin.shenzhen_0526",
        display_name="Shenzhen 0526 22列模型",
        version="2.0.0",
        supported_extensions=(".onnx", ".xml"),
        priority=20,
        description="兼容旧版 Shenzhen 0526 [1, N, 22] 四点装甲板模型（左上黑边填充 + 优先级解码）。",
    )

    def can_handle(self, model_path: Path, probe: ModelProbe | None = None) -> bool:
        if model_path.suffix.lower() not in self.manifest.supported_extensions:
            return False
        if probe is None or not probe.output_shapes:
            return False
        out_shape = probe.output_shapes[0]
        return len(out_shape) == 3 and out_shape[2] == 22

    def load(self, model_path: Path, options: PluginRuntimeOptions) -> LoadedModelSession:
        runtime = open_runtime_session(model_path, options)
        return _Shenzhen0526Session(runtime)
