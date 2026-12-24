"""Tests proving real hot-plug plugin discovery, live Ctrl+R reload, error isolation & ModelSignature."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

from tests.conftest import create_raw_recording

from video_player.application.inference_service import ClipInferenceService
from video_player.application.plugin_manager import PluginManager
from video_player.infrastructure.media.factory import open_video_source

_PLUGIN_TEMPLATE = """
from pathlib import Path
from video_player.domain.models import (
    Detection,
    FramePrediction,
    OverlayPrimitive,
    PrimitiveKind,
)
from video_player.domain.plugin_api import PluginManifest

class _MockSession:
    @property
    def backend_name(self):
        return "MockBackend-v{version}"

    @property
    def class_names(self):
        return ("MockTarget",)

    @property
    def color_names(self):
        return ("蓝", "红")

    def predict(self, frame_bgr, *, conf_thres, iou_thres):
        del frame_bgr, conf_thres, iou_thres
        det = Detection(
            points=((5.0, 5.0), (5.0, 20.0), (20.0, 20.0), (20.0, 5.0)),
            color_id=1,
            class_id=0,
            confidence={conf},
        )
        prim = OverlayPrimitive(
            kind=PrimitiveKind.POINT,
            points=((12.5, 12.5),),
            color_hex="#39C5BB",
        )
        return FramePrediction(detections=(det,), infer_ms=1.5, primitives=(prim,))

    def close(self):
        pass

class _MockPlugin:
    manifest = PluginManifest(
        plugin_id="dropin.mock_detector",
        display_name="Mock Drop-In v{version}",
        version="{version}.0.0",
        supported_extensions=(".mockmodel",),
        priority=5,
        description="Dynamic test plugin",
    )

    def can_handle(self, model_path: Path, probe=None) -> bool:
        del probe
        return model_path.suffix.lower() == ".mockmodel"

    def load(self, model_path: Path, options):
        del model_path, options
        return _MockSession()

def register():
    return _MockPlugin()
"""


def test_dropin_plugin_hot_reload_and_error_isolation(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    plugin_file = plugin_dir / "mock_detector.py"
    plugin_file.write_text(_PLUGIN_TEMPLATE.format(version=1, conf=0.81), encoding="utf-8")

    # Add a broken syntax plugin AND a broken runtime plugin alongside it
    (plugin_dir / "broken_syntax.py").write_text("def register(:\n  pass\n", encoding="utf-8")
    (plugin_dir / "broken_runtime.py").write_text(
        "def register():\n    raise RuntimeError('boom')\n", encoding="utf-8"
    )

    pm = PluginManager(plugin_dirs=[plugin_dir], include_builtins=True, include_entry_points=False)
    records = pm.list_records()
    failed = [r for r in records if not r.loaded]
    loaded_ids = {p.manifest.plugin_id for p in pm.list_plugins()}

    assert len(failed) == 2
    assert "dropin.mock_detector" in loaded_ids
    assert "builtin.armor_v2_11col" in loaded_ids
    assert ".mockmodel" in pm.supported_extensions()

    model_file = tmp_path / "test_a.mockmodel"
    model_file.write_bytes(b"weights-v1")
    rec_dir = create_raw_recording(tmp_path / "rec", num_frames=4)

    svc = ClipInferenceService(pm)
    with closing(open_video_source(rec_dir)) as src:
        key1, handle1, preds1 = svc.infer_clip(src, model_file)
        assert handle1.session.backend_name == "MockBackend-v1"
        assert len(preds1) == 4
        assert preds1[0].detections[0].confidence == 0.81
        assert len(preds1[0].primitives) == 1

        # Hot-modify the drop-in plugin file and reload without restarting Python!
        plugin_file.write_text(_PLUGIN_TEMPLATE.format(version=2, conf=0.97), encoding="utf-8")
        pm.reload_plugins()
        svc.invalidate_after_plugin_reload()

        key2, handle2, preds2 = svc.infer_clip(src, model_file)
        assert key2 != key1
        assert handle2.session.backend_name == "MockBackend-v2"
        assert preds2[0].detections[0].confidence == 0.97

        # Overwrite model file (size & mtime change) -> automatic ModelSignature invalidation
        model_file.write_bytes(b"weights-v2-longer-payload")
        st = model_file.stat()
        os.utime(model_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        key3, _handle3, _preds3 = svc.infer_clip(src, model_file)
        assert key3 != key2
        assert key3.model_signature != key2.model_signature

        # A/B model caching: second model caches independently without erasing first
        model_b = tmp_path / "test_b.mockmodel"
        model_b.write_bytes(b"weights-b")
        key_b, _, _ = svc.infer_clip(src, model_b)
        assert svc.get_cached_predictions(key3) is not None
        assert svc.get_cached_predictions(key_b) is not None

    svc.close_active_session()
