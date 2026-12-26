"""Built-in plugin for model_train_v2 `[1, N, 11]` pose+color armor models (any HxW)."""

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
from ...infrastructure.runtime.nms import nms_quads
from ...infrastructure.runtime.preprocess import prepare_blob
from .runtime_factory import (
    TensorRuntimeSession,
    open_runtime_session,
    parse_name_list_metadata,
)

POSE_COLOR_FIELDS: tuple[str, ...] = (
    "xLT",
    "yLT",
    "xLB",
    "yLB",
    "xRB",
    "yRB",
    "xRT",
    "yRT",
    "class_id",
    "color_id",
    "confidence",
)
DEFAULT_V2_CLASS_NAMES: tuple[str, ...] = ("3 号步兵", "前哨站")
DEFAULT_V2_COLOR_NAMES: tuple[str, ...] = ("蓝", "红", "暗")


class _ArmorV2Session:
    def __init__(self, runtime: TensorRuntimeSession) -> None:
        self._runtime = runtime
        fields = runtime.metadata.get("output_fields")
        if fields is not None and tuple(fields.split(",")) != POSE_COLOR_FIELDS:
            raise ValueError(f"四角颜色模型的输出列顺序不兼容：{fields}")
        self._class_names = parse_name_list_metadata(
            runtime.metadata, "class_names", DEFAULT_V2_CLASS_NAMES
        )
        self._color_names = parse_name_list_metadata(
            runtime.metadata, "color_names", DEFAULT_V2_COLOR_NAMES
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

        if raw.ndim == 2 and raw.shape[1] == len(POSE_COLOR_FIELDS):
            rows = raw
        elif raw.ndim == 3 and raw.shape[0] == 1 and raw.shape[2] == len(POSE_COLOR_FIELDS):
            rows = raw[0]
        else:
            raise ValueError(f"模型输出应为 1 × N × 11，实际为 {raw.shape}")

        valid = (
            np.isfinite(rows).all(axis=1)
            & (rows[:, 10] >= conf_thres)
            & (rows[:, 8] >= 0)
            & (rows[:, 8] < len(self._class_names))
            & (rows[:, 9] >= 0)
            & (rows[:, 9] < len(self._color_names))
        )
        rows = rows[valid]
        if len(rows) == 0:
            return FramePrediction(detections=(), infer_ms=infer_ms)

        pts_orig = meta.input_to_orig_points(rows[:, :8].reshape(-1, 4, 2))
        scores = rows[:, 10]
        if 0.0 < iou_thres < 1.0 and len(rows) > 1:
            groups = np.rint(rows[:, 8]).astype(np.int64) * 16 + np.rint(rows[:, 9]).astype(
                np.int64
            )
            kept = nms_quads(pts_orig, scores, iou_threshold=iou_thres, group_keys=groups)
        else:
            kept = np.argsort(-scores).tolist()

        detections = tuple(
            Detection(
                points=tuple((float(x), float(y)) for x, y in pts_orig[idx]),
                color_id=round(float(rows[idx, 9])),
                class_id=round(float(rows[idx, 8])),
                confidence=min(max(float(scores[idx]), 0.0), 1.0),
                shape=ShapeKind.QUAD,
            )
            for idx in kept
        )
        return FramePrediction(detections=detections, infer_ms=infer_ms)

    def close(self) -> None:
        self._runtime.close()


class ArmorV2ElevenColPlugin:
    """Detector plugin for model_train_v2 `[1, N, 11]` ONNX & OpenVINO IR models."""

    manifest = PluginManifest(
        plugin_id="builtin.armor_v2_11col",
        display_name="Armor v2 11列四点颜色模型",
        version="2.0.0",
        supported_extensions=(".onnx", ".xml"),
        priority=10,
        description="支持 model_train_v2 与 legacy pose_color 导出的 [1, N, 11] 任意分辨率模型（含 640×640 / 480×640）。",
    )

    def can_handle(self, model_path: Path, probe: ModelProbe | None = None) -> bool:
        if model_path.suffix.lower() not in self.manifest.supported_extensions:
            return False
        if probe is None:
            return False
        fields = probe.metadata.get("output_fields", "")
        if fields:
            parsed = tuple(part.strip() for part in fields.split(",") if part.strip())
            if parsed == POSE_COLOR_FIELDS:
                return True
        if not probe.output_shapes:
            return False
        out_shape = probe.output_shapes[0]
        return (len(out_shape) == 3 and out_shape[2] == len(POSE_COLOR_FIELDS)) or (
            len(out_shape) == 2 and out_shape[1] == len(POSE_COLOR_FIELDS)
        )

    def load(self, model_path: Path, options: PluginRuntimeOptions) -> LoadedModelSession:
        runtime = open_runtime_session(model_path, options)
        return _ArmorV2Session(runtime)
