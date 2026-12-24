"""Built-in fallback plugin for generic YOLO bounding-box models (`[1, N, 6]` or `[1, 4+C, N]`)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from ...domain.models import Detection, FramePrediction, ShapeKind
from ...domain.plugin_api import (
    LoadedModelSession,
    ModelProbe,
    PluginManifest,
    PluginRuntimeOptions,
)
from ...infrastructure.runtime.nms import nms_boxes
from ...infrastructure.runtime.preprocess import prepare_blob
from .runtime_factory import (
    TensorRuntimeSession,
    open_runtime_session,
    parse_name_list_metadata,
)

DEFAULT_BBOX_COLORS: tuple[str, ...] = ("蓝", "红", "暗", "目标")


class _YoloBboxSession:
    def __init__(self, runtime: TensorRuntimeSession) -> None:
        self._runtime = runtime
        self._class_names = parse_name_list_metadata(runtime.metadata, "class_names", ())
        self._color_names = parse_name_list_metadata(
            runtime.metadata, "color_names", DEFAULT_BBOX_COLORS
        )

    @property
    def backend_name(self) -> str:
        return self._runtime.backend_name

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._class_names

    @property
    def color_names(self) -> tuple[str, ...]:
        return self._color_names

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
            mode="letterbox",
            rgb=True,
            normalize=True,
            pad_value=114,
        )
        raw = self._runtime.run(blob)
        infer_ms = (perf_counter() - t0) * 1000.0

        if raw.ndim != 3 or raw.shape[0] != 1:
            raise ValueError(f"通用 YOLO 检测框模型输出应为 [1, *, *]，实际为 {raw.shape}")

        arr = raw[0]
        if arr.shape[1] == 6:
            # End-to-end [1, N, 6]: x1, y1, x2, y2, score, class_id
            valid = np.isfinite(arr).all(axis=1) & (arr[:, 4] >= conf_thres)
            if not valid.any():
                return FramePrediction(detections=(), infer_ms=infer_ms)
            rows = arr[valid]
            boxes_in = rows[:, :4]
            scores = rows[:, 4]
            class_ids = np.rint(rows[:, 5]).astype(np.int64)
        else:
            # Standard [1, 4+C, N] or [1, N, 4+C] (cx, cy, w, h, cls_scores...)
            rows = arr.T if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5 else arr
            if rows.shape[1] < 5:
                raise ValueError(f"无法解析通用检测框输出形状：{raw.shape}")
            cls_scores = rows[:, 4:]
            class_ids = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(rows)), class_ids]
            valid = np.isfinite(rows).all(axis=1) & (scores >= conf_thres)
            if not valid.any():
                return FramePrediction(detections=(), infer_ms=infer_ms)
            cx = rows[valid, 0]
            cy = rows[valid, 1]
            bw = rows[valid, 2]
            bh = rows[valid, 3]
            boxes_in = np.stack(
                [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1
            )
            scores = scores[valid]
            class_ids = class_ids[valid]

        corners_in = np.stack(
            [
                np.stack([boxes_in[:, 0], boxes_in[:, 1]], axis=1),
                np.stack([boxes_in[:, 0], boxes_in[:, 3]], axis=1),
                np.stack([boxes_in[:, 2], boxes_in[:, 3]], axis=1),
                np.stack([boxes_in[:, 2], boxes_in[:, 1]], axis=1),
            ],
            axis=1,
        )
        corners_orig = meta.input_to_orig_points(corners_in)
        boxes_orig = np.concatenate([corners_orig.min(axis=1), corners_orig.max(axis=1)], axis=-1)
        kept = nms_boxes(boxes_orig, scores, iou_threshold=iou_thres, group_keys=class_ids)

        detections = tuple(
            Detection(
                points=tuple((float(x), float(y)) for x, y in corners_orig[i]),
                color_id=int(class_ids[i]) % max(len(self._color_names), 1),
                class_id=int(class_ids[i]),
                confidence=min(max(float(scores[i]), 0.0), 1.0),
                shape=ShapeKind.BBOX,
            )
            for i in kept
        )
        return FramePrediction(detections=detections, infer_ms=infer_ms)

    def close(self) -> None:
        self._runtime.close()


class YoloBboxPlugin:
    """Fallback plugin for generic YOLO `[1, N, 6]` or `[1, 4+C, N]` bounding-box models."""

    manifest = PluginManifest(
        plugin_id="builtin.yolo_bbox",
        display_name="通用 YOLO 检测框模型",
        version="2.0.0",
        supported_extensions=(".onnx", ".xml"),
        priority=40,
        description="支持通用 [1, N, 6] (NMS-free) 与 [1, 4+C, N] 目标检测框模型（用于目标/哨兵/能量机关验证）。",
    )

    def can_handle(self, model_path: Path, probe: ModelProbe | None = None) -> bool:
        if model_path.suffix.lower() not in self.manifest.supported_extensions:
            return False
        if probe is None or not probe.output_shapes:
            return False
        out_shape = probe.output_shapes[0]
        if len(out_shape) != 3:
            return False
        d1, d2 = out_shape[1], out_shape[2]
        if d2 == 6:
            return True
        if isinstance(d1, int) and d1 >= 5 and (d2 is None or (isinstance(d2, int) and d2 > d1)):
            return True
        return isinstance(d2, int) and d2 >= 5 and d2 not in (11, 21, 22)

    def load(self, model_path: Path, options: PluginRuntimeOptions) -> LoadedModelSession:
        runtime = open_runtime_session(model_path, options)
        return _YoloBboxSession(runtime)
