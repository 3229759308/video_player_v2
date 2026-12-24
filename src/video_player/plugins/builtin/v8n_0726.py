"""Built-in plugin for legacy v8n-0726 `[1, 21, N]` / `[1, N, 21]` custom-head models."""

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

V8N_CLASS_NAMES: tuple[str, ...] = (
    "哨兵",
    "英雄",
    "工程",
    "3 号步兵",
    "4 号步兵",
    "5 号步兵",
    "前哨站",
    "基地小装甲",
    "基地大装甲",
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80.0, 80.0)))


class _V8n0726Session:
    def __init__(self, runtime: TensorRuntimeSession, options: PluginRuntimeOptions) -> None:
        self._runtime = runtime
        extra = options.extra
        mode = str(extra.get("preprocess", "stretch"))
        self._preprocess_mode = mode if mode in ("stretch", "letterbox") else "stretch"
        self._scores_are_logits = bool(extra.get("scores_are_logits", False))

    @property
    def backend_name(self) -> str:
        return self._runtime.backend_name

    @property
    def class_names(self) -> tuple[str, ...]:
        return V8N_CLASS_NAMES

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
            mode=self._preprocess_mode,
            rgb=True,
            normalize=True,
        )
        raw = self._runtime.run(blob)
        infer_ms = (perf_counter() - t0) * 1000.0

        if raw.ndim != 3 or raw.shape[0] != 1:
            raise ValueError(f"v8n_0726 输出维度应为 3 维且 batch=1，实际为 {raw.shape}")
        arr = raw[0]
        if arr.shape[0] == 21 and arr.shape[1] != 21:
            rows = arr.T
        elif arr.shape[1] == 21:
            rows = arr
        else:
            raise ValueError(f"v8n_0726 输出通道应为 21，实际为 {raw.shape}")

        color_scores = rows[:, 0:4]
        class_scores = rows[:, 4:13]
        if self._scores_are_logits:
            color_scores = _sigmoid(color_scores)
            class_scores = _sigmoid(class_scores)

        color_ids = color_scores.argmax(axis=1)
        class_ids = class_scores.argmax(axis=1)
        idx_range = np.arange(len(rows))
        scores = color_scores[idx_range, color_ids] * class_scores[idx_range, class_ids]

        valid = np.isfinite(rows).all(axis=1) & (scores >= conf_thres)
        if not valid.any():
            return FramePrediction(detections=(), infer_ms=infer_ms)

        pts_orig = meta.input_to_orig_points(rows[valid, 13:21].reshape(-1, 4, 2))
        f_scores = scores[valid]
        f_colors = color_ids[valid]
        f_classes = class_ids[valid]
        groups = f_colors * 100 + f_classes
        kept = nms_quads(pts_orig, f_scores, iou_threshold=iou_thres, group_keys=groups)

        detections = tuple(
            Detection(
                points=tuple((float(x), float(y)) for x, y in pts_orig[i]),
                color_id=int(f_colors[i]),
                class_id=int(f_classes[i]),
                confidence=min(max(float(f_scores[i]), 0.0), 1.0),
                shape=ShapeKind.QUAD,
            )
            for i in kept
        )
        return FramePrediction(detections=detections, infer_ms=infer_ms)

    def close(self) -> None:
        self._runtime.close()


class V8n0726Plugin:
    """Detector plugin for legacy v8n-0726 `[1, 21, N]` or `[1, N, 21]` models."""

    manifest = PluginManifest(
        plugin_id="builtin.v8n_0726",
        display_name="v8n 0726 21通道模型",
        version="2.0.0",
        supported_extensions=(".onnx", ".xml"),
        priority=30,
        description="兼容旧版 v8n-0726 [1, 21, N] / [1, N, 21] 四色九类四点检测头。",
    )

    def can_handle(self, model_path: Path, probe: ModelProbe | None = None) -> bool:
        if model_path.suffix.lower() not in self.manifest.supported_extensions:
            return False
        if probe is None or not probe.output_shapes:
            return False
        out_shape = probe.output_shapes[0]
        return len(out_shape) == 3 and (out_shape[1] == 21 or out_shape[2] == 21)

    def load(self, model_path: Path, options: PluginRuntimeOptions) -> LoadedModelSession:
        runtime = open_runtime_session(model_path, options)
        return _V8n0726Session(runtime, options)
