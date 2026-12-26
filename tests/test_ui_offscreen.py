"""Offscreen Qt6 GUI tests verifying Creeper-Qt MD3 theme, widgets, playback, and hot-plug UX."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tests.conftest import create_raw_recording, create_standard_video
from video_player.application.plugin_manager import PluginManager
from video_player.application.settings_service import SettingsService
from video_player.ui.dialogs.batch_extract_dialog import BatchExtractDialog
from video_player.ui.dialogs.plugin_manager_dialog import PluginManagerDialog
from video_player.ui.main_window import MainWindow
from video_player.ui.theme.theme_manager import ThemeManager
from video_player.ui.widgets.md3_widgets import Md3Badge, Md3Button, Md3Slider, Md3Switch

_UI_MOCK_PLUGIN = """
from pathlib import Path
from video_player.domain.models import Detection, FramePrediction
from video_player.domain.plugin_api import PluginManifest

class _Sess:
    backend_name = "UI-Mock"
    class_names = ("3 号步兵",)
    color_names = ("蓝", "红")

    def predict(self, frame_bgr, *, conf_thres, iou_thres):
        del frame_bgr, conf_thres, iou_thres
        det = Detection(
            points=((4.0, 4.0), (4.0, 20.0), (20.0, 20.0), (20.0, 4.0)),
            color_id=0,
            class_id=0,
            confidence=0.95,
        )
        return FramePrediction(detections=(det,), infer_ms=1.2)

    def close(self):
        pass

class _Plug:
    manifest = PluginManifest(
        plugin_id="dropin.ui_mock",
        display_name="UI Mock Plugin",
        version="1.0.0",
        supported_extensions=(".uimock",),
        priority=1,
    )

    def can_handle(self, model_path: Path, probe=None) -> bool:
        del probe
        return model_path.suffix.lower() == ".uimock"

    def load(self, model_path: Path, options):
        del model_path, options
        return _Sess()

def register():
    return _Plug()
"""


def test_creeper_md3_theme_and_custom_widgets(qapp) -> None:
    del qapp
    theme = ThemeManager(pack_id="blue_miku", dark_mode=True)
    assert theme.scheme.is_dark is True
    dark_primary = theme.scheme.primary

    theme.toggle_dark_mode()
    assert theme.scheme.is_dark is False
    assert theme.scheme.primary != dark_primary

    theme.set_pack("golden_harvest")
    assert theme.pack_id == "golden_harvest"

    slider = Md3Slider(theme, minimum=0, maximum=100, value=20)
    seen_values: list[int] = []
    slider.value_changed.connect(seen_values.append)
    slider.setValue(65)
    assert slider.value() == 65
    assert seen_values == [65]

    switch = Md3Switch(theme, checked=False)
    assert switch.isChecked() is False
    switch.click()
    assert switch.isChecked() is True

    btn = Md3Button("测试按钮", theme, variant="filled")
    btn.set_variant("danger")
    badge = Md3Badge("100%", theme, variant="primary")
    badge.set_variant("error")


def test_main_window_end_to_end_offscreen(qapp, tmp_path: Path) -> None:
    # Build mixed recording tree with 2 folder groups
    videos_root = tmp_path / "media"
    create_raw_recording(videos_root / "group1" / "raw_a", num_frames=5)
    create_standard_video(videos_root / "group2" / "vid_b.avi", num_frames=6)

    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "ui_mock.py").write_text(_UI_MOCK_PLUGIN, encoding="utf-8")
    (plugin_dir / "bad_plugin.py").write_text("raise ValueError('bad')\n", encoding="utf-8")

    model_a = tmp_path / "model_a.uimock"
    model_b = tmp_path / "model_b.uimock"
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"bb")

    settings_svc = SettingsService(tmp_path / "settings.json")
    pm = PluginManager(plugin_dirs=[plugin_dir], include_builtins=True, include_entry_points=False)

    win = MainWindow(
        settings_service=settings_svc,
        plugin_manager=pm,
        initial_videos=videos_root,
        initial_output=tmp_path / "single_out",
        initial_model=model_a,
    )
    win.load_model_file(model_b)
    win.show()
    qapp.processEvents()

    # Step frames (D / A)
    win.step_frame(1)
    assert win._current_index == 1
    win.step_frame(-1)
    assert win._current_index == 0

    # Preview exposure must NOT alter saved raw PNG via J
    raw_ref = win._current_frame_bgr.copy()  # type: ignore[union-attr]
    win.canvas.set_exposure_ev(3.5)
    win.save_current_frame()
    saved_pngs = list((tmp_path / "single_out").rglob("*.png"))
    assert len(saved_pngs) == 1
    loaded_png = cv2.imread(str(saved_pngs[0]), cv2.IMREAD_COLOR)
    assert np.array_equal(loaded_png, raw_ref)

    # Folder navigation (Shift+S / Shift+W) & clip navigation (W / S)
    win.navigate_folder(1)
    assert win._current_clip is not None
    assert win._current_clip.display_name == "vid_b"
    win.navigate_folder(-1)
    assert win._current_clip.display_name == "raw_a"

    # Toggle overlay [E] & theme mode
    win.toggle_overlay()
    assert win.plugin_panel.overlay_switch.isChecked() is False
    win.toggle_overlay()
    assert win.plugin_panel.overlay_switch.isChecked() is True
    win.toggle_dark_mode()

    # Run clip inference [F] and wait cleanly
    win.toggle_clip_inference()
    assert win._inference_worker is not None
    win._inference_worker.wait(5000)
    qapp.processEvents()
    assert win._current_prediction() is not None
    assert len(win._current_prediction().detections) == 1  # type: ignore[union-attr]

    # A/B model switch [ / ] and Ctrl+R hot-reload
    win.switch_model(-1)
    win.reload_plugins()

    # Dialog instantiation smoke
    pm_dlg = PluginManagerDialog(win.theme, win.plugin_manager, parent=win)
    assert pm_dlg.table.rowCount() >= 5
    pm_dlg.close()

    batch_dlg = BatchExtractDialog(win.theme, initial_input=videos_root, parent=win)
    batch_dlg.close()

    win.close()
    qapp.processEvents()


def test_main_window_release_catalog_and_refresh(qapp, tmp_path: Path, monkeypatch) -> None:
    import json

    releases_dir = tmp_path / "releases"
    releases_dir.mkdir()
    monkeypatch.setenv("VIDEO_PLAYER_MODEL_DIRS", str(releases_dir))
    (releases_dir / "rel_b0.xml").write_bytes(b"xml0")
    (releases_dir / "rel_b1.xml").write_bytes(b"xml1")
    (releases_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release_id": "v2.0-test",
                "models": [
                    {
                        "release_name": "rel_b1",
                        "tier": "primary_accuracy",
                        "recommended_default": True,
                        "files": {"xml": {"filename": "rel_b1.xml"}},
                    },
                    {
                        "release_name": "rel_b0",
                        "tier": "high_speed",
                        "recommended_default": False,
                        "files": {"xml": {"filename": "rel_b0.xml"}},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    settings_svc = SettingsService(tmp_path / "settings.json")
    cfg = settings_svc.load()
    cfg.model_dirs = [str(releases_dir)]
    cfg.last_model_path = ""
    settings_svc.save(cfg)

    pm = PluginManager(plugin_dirs=[], include_builtins=True, include_entry_points=False)
    win = MainWindow(settings_service=settings_svc, plugin_manager=pm)
    qapp.processEvents()

    assert win._active_model_path == (releases_dir / "rel_b1.xml").resolve()
    assert "★ [Release·主力精度]" in win.plugin_panel.current_model_label()
    assert "v2.0-test" in win.plugin_panel.model_combo.toolTip()

    # Drop a brand-new release file and refresh without restarting the app
    (releases_dir / "rel_b2_new.xml").write_bytes(b"xml2")
    win.refresh_models()
    assert win.plugin_panel.model_combo.count() == 3

    win.switch_model(1)
    assert win._active_model_path == (releases_dir / "rel_b0.xml").resolve()

    # Switching to onnxruntime backend while on .xml auto-switches to sibling .onnx if present
    (releases_dir / "rel_b0.onnx").write_bytes(b"onnx0")
    win.refresh_models()
    win._on_backend_selected("onnxruntime")
    assert win._active_model_path == (releases_dir / "rel_b0.onnx").resolve()

    win.close()
    qapp.processEvents()
