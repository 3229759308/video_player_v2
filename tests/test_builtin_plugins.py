"""Tests for all 4 built-in plugins using real synthetic ONNX models + optional legacy IR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import build_constant_onnx
from video_player.application.plugin_manager import PluginManager
from video_player.domain.models import ShapeKind
from video_player.domain.plugin_api import PluginRuntimeOptions


def _sample_frame(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 120, dtype=np.uint8)


def test_builtin_armor_v2_11col_any_resolution_and_metadata(tmp_path: Path) -> None:
    # 480x640 input with 320x240 image -> letterbox scale = 2.0, pad = (0, 0)
    # Row layout: xLT, yLT, xLB, yLB, xRB, yRB, xRT, yRT, class_id, color_id, confidence
    out = np.zeros((1, 2, 11), dtype=np.float32)
    out[0, 0] = [100, 100, 100, 200, 200, 200, 200, 100, 1, 0, 0.91]
    out[0, 1] = [10, 10, 10, 20, 20, 20, 20, 10, 0, 1, 0.10]  # below conf_thres

    model_path = build_constant_onnx(
        tmp_path / "armor_480x640.onnx",
        input_hw=(480, 640),
        output_array=out,
        metadata={
            "class_names": '["3 号步兵", "自定义前哨站"]',
            "color_names": '["蓝方", "红方", "熄灭"]',
        },
    )

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    plugin, session = pm.open_session(
        model_path,
        options=PluginRuntimeOptions(backend_preference="onnxruntime"),
    )
    try:
        assert plugin.manifest.plugin_id == "builtin.armor_v2_11col"
        assert session.class_names == ("3 号步兵", "自定义前哨站")
        assert session.color_names == ("蓝方", "红方", "熄灭")

        pred = session.predict(_sample_frame(320, 240), conf_thres=0.5, iou_thres=0.45)
        assert len(pred.detections) == 1
        det = pred.detections[0]
        assert det.class_id == 1
        assert det.color_id == 0
        assert det.shape == ShapeKind.QUAD
        assert det.points[0] == pytest.approx((50.0, 50.0), abs=0.5)
        assert det.points[2] == pytest.approx((100.0, 100.0), abs=0.5)
    finally:
        session.close()


def test_builtin_shenzhen_0526_22col(tmp_path: Path) -> None:
    out = np.zeros((1, 1, 22), dtype=np.float32)
    # 320x240 image -> top_left scale = 640 / 320 = 2.0
    out[0, 0, 0:8] = [40, 60, 40, 100, 120, 100, 120, 60]
    out[0, 0, 8] = 4.0  # sigmoid(4.0) ~= 0.982
    out[0, 0, 9:13] = [0.1, 3.0, -1.0, -2.0]  # color 1 (red)
    out[0, 0, 13:22] = [-1, -1, -1, 2.5, -1, -1, -1, -1, -1]  # class 3 (3 号步兵)

    model_path = build_constant_onnx(
        tmp_path / "shenzhen_0526.onnx",
        input_hw=(640, 640),
        output_array=out,
    )

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    plugin, session = pm.open_session(model_path)
    try:
        assert plugin.manifest.plugin_id == "builtin.shenzhen_0526"
        pred = session.predict(_sample_frame(320, 240), conf_thres=0.5, iou_thres=0.3)
        assert len(pred.detections) == 1
        det = pred.detections[0]
        assert det.color_id == 1
        assert det.class_id == 3
        assert det.points[0] == pytest.approx((20.0, 30.0), abs=0.5)
    finally:
        session.close()


def test_builtin_v8n_0726_21ch(tmp_path: Path) -> None:
    # [1, 21, 2] format (channels first)
    out = np.zeros((1, 21, 2), dtype=np.float32)
    out[0, 0, 0] = 0.9  # color 0 (blue)
    out[0, 4 + 6, 0] = 0.9  # class 6 (outpost)
    out[0, 13:21, 0] = [64, 64, 64, 128, 128, 128, 128, 64]

    model_path = build_constant_onnx(
        tmp_path / "v8n_0726.onnx",
        input_hw=(640, 640),
        output_array=out,
    )

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    plugin, session = pm.open_session(model_path)
    try:
        assert plugin.manifest.plugin_id == "builtin.v8n_0726"
        pred = session.predict(_sample_frame(320, 320), conf_thres=0.5, iou_thres=0.45)
        assert len(pred.detections) == 1
        det = pred.detections[0]
        assert det.color_id == 0
        assert det.class_id == 6
        assert det.points[0] == pytest.approx((32.0, 32.0), abs=0.5)
    finally:
        session.close()


def test_builtin_yolo_bbox_6col(tmp_path: Path) -> None:
    out = np.zeros((1, 1, 6), dtype=np.float32)
    # x1, y1, x2, y2, conf, cls
    out[0, 0] = [100, 100, 200, 200, 0.88, 2]
    model_path = build_constant_onnx(
        tmp_path / "generic_yolo_bbox.onnx",
        input_hw=(640, 640),
        output_array=out,
    )

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    plugin, session = pm.open_session(model_path)
    try:
        assert plugin.manifest.plugin_id == "builtin.yolo_bbox"
        pred = session.predict(_sample_frame(640, 640), conf_thres=0.5, iou_thres=0.45)
        assert len(pred.detections) == 1
        det = pred.detections[0]
        assert det.shape == ShapeKind.BBOX
        assert det.class_id == 2
        assert len(det.points) == 4
    finally:
        session.close()


def test_builtin_armor_v2_11col_dynamic_onnx_shape_via_metadata(tmp_path: Path) -> None:
    """QAT INT8 ONNX exports may have symbolic output dims; output_fields metadata must route."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out = np.zeros((1, 2, 11), dtype=np.float32)
    out[0, 0] = [100, 100, 100, 200, 200, 200, 200, 100, 0, 1, 0.92]
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 480, 640])
    out_vi = helper.make_tensor_value_info(
        "detections",
        TensorProto.FLOAT,
        [1, "Unsqueezedetections_dim_1", "Unsqueezedetections_dim_2"],
    )
    const_node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["detections"],
        value=numpy_helper.from_array(out, name="const_out"),
    )
    shape_node = helper.make_node("Shape", inputs=["images"], outputs=["_img_shape"])
    graph = helper.make_graph([shape_node, const_node], "qat_dynamic", [inp], [out_vi])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for k, v in {
        "output_fields": "xLT,yLT,xLB,yLB,xRB,yRB,xRT,yRT,class_id,color_id,confidence",
        "class_names": '{"0": "3 号步兵", "1": "前哨站"}',
        "color_names": '{"0": "蓝", "1": "红", "2": "暗"}',
    }.items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v

    model_path = tmp_path / "armor_v2_dynamic_qat.onnx"
    onnx.save(model, str(model_path))

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    plugin, session = pm.open_session(
        model_path,
        options=PluginRuntimeOptions(backend_preference="onnxruntime"),
    )
    try:
        assert plugin.manifest.plugin_id == "builtin.armor_v2_11col"
        assert session.class_names == ("3 号步兵", "前哨站")
        assert session.color_names == ("蓝", "红", "暗")
        pred = session.predict(_sample_frame(320, 240), conf_thres=0.5, iou_thres=0.45)
        assert len(pred.detections) == 1
        assert pred.detections[0].class_id == 0
        assert pred.detections[0].color_id == 1
    finally:
        session.close()


@pytest.mark.integration
def test_mounted_data_models_zoo() -> None:
    models_root = Path("/data/models")
    if not models_root.is_dir():
        pytest.skip("Mounted /data/models directory not present")

    checks = [
        (
            models_root / "releases" / "armor_v2_hgnetv2_b1_p3p4_qat_int8_640x480.xml",
            "builtin.armor_v2_11col",
        ),
        (
            models_root / "releases" / "armor_v2_hgnetv2_b1_p3p4_qat_int8_640x480.onnx",
            "builtin.armor_v2_11col",
        ),
        (
            models_root / "releases" / "armor_v2_hgnetv2_b0_p3p4_qat_int8_640x480.xml",
            "builtin.armor_v2_11col",
        ),
        (
            models_root / "releases" / "armor_v2_hgnetv2_b0_p3p4_qat_int8_640x480.onnx",
            "builtin.armor_v2_11col",
        ),
        (models_root / "baselines" / "yolo26n_pose_color_qat_int8.xml", "builtin.armor_v2_11col"),
        (
            models_root / "baselines" / "yolo26n_pose_color_qat_int8_640x480.xml",
            "builtin.armor_v2_11col",
        ),
        (models_root / "teachers" / "shenzhen-0526.onnx", "builtin.shenzhen_0526"),
        (
            models_root / "teachers" / "Infantry-v8n-fp16-20260726-D1.8w-B16.onnx",
            "builtin.v8n_0726",
        ),
    ]
    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    verified = 0
    for model_path, expected_plugin_id in checks:
        if not model_path.is_file():
            continue
        plugin, session = pm.open_session(model_path)
        try:
            assert plugin.manifest.plugin_id == expected_plugin_id
            if model_path.parent.name == "releases":
                assert session.class_names == ("3 号步兵", "前哨站")
                assert session.color_names == ("蓝", "红", "暗")
            pred = session.predict(_sample_frame(640, 480), conf_thres=0.25, iou_thres=0.45)
            assert pred.infer_ms >= 0.0
            verified += 1
        finally:
            session.close()
    assert verified > 0
