"""Shared pytest helpers for synthetic Bayer RAW/CSV recordings, AVI videos, and ONNX models."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import numpy as np
import pytest


def create_raw_recording(
    folder: Path,
    *,
    num_frames: int = 6,
    width: int = 64,
    height: int = 48,
    truncate_tail: int = 0,
    fps: float = 50.0,
) -> Path:
    """Create a valid paired record.csv + record.raw Bayer recording on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    frame_size = width * height
    step_ns = int(1e9 / fps)
    written_frames = max(0, num_frames - truncate_tail)

    with (folder / "record.raw").open("wb") as raw_f:
        for i in range(written_frames):
            img = np.full((height, width), (20 + i * 30) % 250, dtype=np.uint8)
            raw_f.write(img.tobytes())

    fields = [
        "raw_offset_bytes",
        "raw_size_bytes",
        "width",
        "height",
        "opencv_cvt_color_code",
        "exposure_timestamp_ns",
    ]
    with (folder / "record.csv").open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fields)
        writer.writeheader()
        for i in range(num_frames):
            writer.writerow(
                {
                    "raw_offset_bytes": i * frame_size,
                    "raw_size_bytes": frame_size,
                    "width": width,
                    "height": height,
                    "opencv_cvt_color_code": cv2.COLOR_BayerRG2BGR,
                    "exposure_timestamp_ns": 1_000_000_000 + i * step_ns,
                }
            )
    return folder


def create_standard_video(
    video_path: Path,
    *,
    num_frames: int = 8,
    width: int = 64,
    height: int = 48,
    fps: float = 25.0,
) -> Path:
    """Create a valid MJPG AVI video file for testing StandardVideoSource."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {video_path}")
    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (30 + i * 25) % 255
            frame[:, :, 1] = 80
            frame[:, :, 2] = 160
            writer.write(frame)
    finally:
        writer.release()
    return video_path


def build_constant_onnx(
    model_path: Path,
    *,
    input_hw: tuple[int, int] = (640, 640),
    output_array: np.ndarray,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Build a minimal valid ONNX graph returning a constant tensor for plugin tests."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    arr = np.asarray(output_array, dtype=np.float32)
    in_h, in_w = input_hw

    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, in_h, in_w])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(arr.shape))
    const_tensor = numpy_helper.from_array(arr, name="const_out")
    const_node = helper.make_node("Constant", inputs=[], outputs=["output"], value=const_tensor)

    # Keep input referenced lightly so ONNX Runtime keeps the input tensor alive
    shape_node = helper.make_node("Shape", inputs=["images"], outputs=["_img_shape"])
    graph = helper.make_graph(
        [shape_node, const_node],
        "synthetic_detector",
        [inp],
        [out],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    if metadata:
        for k, v in metadata.items():
            entry = model.metadata_props.add()
            entry.key = k
            entry.value = v

    model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_path))
    return model_path


@pytest.fixture(scope="session")
def qapp():
    """Session-scoped offscreen QApplication for GUI widget and MainWindow tests."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(["video-player-test"])
    return app
