"""Main window wiring Creeper-Qt MD3 UI, exact timestamp playback, extraction, and hot-plug inference."""

from __future__ import annotations

import logging
from pathlib import Path
from time import monotonic

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..application.extraction_service import save_single_frame
from ..application.inference_service import (
    ActiveSessionHandle,
    ClipInferenceService,
    InferenceCacheKey,
)
from ..application.label_bridge_service import export_frame_with_label_v2
from ..application.library_service import discover_clips, discover_model_catalog
from ..application.plugin_manager import PluginManager
from ..application.settings_service import AppSettings, SettingsService
from ..domain.models import ExtractionPolicy, FramePrediction, MediaClipInfo
from ..domain.plugin_api import ModelSignature, PluginRuntimeOptions
from ..domain.ports import VideoSource
from ..domain.timeline import frame_index_at_time
from ..infrastructure.media.factory import open_video_source
from ..infrastructure.platform.paths import (
    default_data_dir,
    default_output_dirs,
    default_videos_dir,
)
from ..infrastructure.runtime.ort_session import is_cuda_available
from .canvas.video_canvas import VideoCanvas
from .dialogs.batch_extract_dialog import BatchExtractDialog
from .dialogs.help_dialog import HelpDialog
from .dialogs.plugin_manager_dialog import PluginManagerDialog
from .panels.clip_info_panel import ClipInfoPanel
from .panels.extraction_panel import ExtractionPanel
from .panels.library_panel import LibraryPanel
from .panels.plugin_inference_panel import PluginInferencePanel
from .panels.transport_bar import TransportBar
from .theme.color_scheme import THEME_PACKS
from .theme.theme_manager import ThemeManager
from .widgets.md3_widgets import Md3Badge, Md3Button, Md3Card
from .workers.extraction_worker import ClipExtractionWorker
from .workers.inference_worker import ClipInferenceWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Creeper-Qt Material Design 3 main player & hot-pluggable model verification workbench."""

    def __init__(
        self,
        *,
        settings_service: SettingsService | None = None,
        plugin_manager: PluginManager | None = None,
        initial_videos: Path | None = None,
        initial_output: Path | None = None,
        initial_model: Path | None = None,
        initial_plugin: str | None = None,
        theme_pack: str | None = None,
        dark_mode: bool | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_service = settings_service or SettingsService()
        self.settings: AppSettings = self._settings_service.load()

        pack_id = theme_pack if theme_pack in THEME_PACKS else self.settings.theme_pack
        is_dark = self.settings.dark_mode if dark_mode is None else bool(dark_mode)
        self.theme = ThemeManager(pack_id=pack_id, dark_mode=is_dark, parent=self)

        plugin_dirs = [Path(p) for p in self.settings.plugin_dirs if p.strip()]
        self.plugin_manager = plugin_manager or PluginManager(plugin_dirs=plugin_dirs)
        self.inference_service = ClipInferenceService(self.plugin_manager)

        # Playback & clip state
        self._source_root: Path | None = None
        self._current_clip: MediaClipInfo | None = None
        self._source: VideoSource | None = None
        self._current_index: int = 0
        self._current_frame_bgr: np.ndarray | None = None
        self._playing: bool = False
        self._play_anchor_wall: float = 0.0
        self._play_anchor_media: float = 0.0
        self._speed: float = 1.0

        # Active model & metadata state
        self._extra_models: list[Path] = []
        self._active_model_path: Path | None = None
        self._cuda_available: bool = is_cuda_available()
        self._active_plugin_id: str = initial_plugin or self.settings.active_plugin_id or "auto"
        self._backend_pref: str = self.settings.backend_preference or "auto"
        self._active_cache_key: InferenceCacheKey | None = None
        self._active_class_names: tuple[str, ...] = ()
        self._active_color_names: tuple[str, ...] = ("蓝", "红", "暗", "混色")

        # Output paths
        default_single, default_batch = default_output_dirs(None)
        self._custom_single_output = initial_output is not None or bool(
            self.settings.single_output_dir
        )
        self._custom_batch_output = bool(self.settings.batch_output_dir)
        self._single_output_dir = (
            initial_output.expanduser()
            if initial_output is not None
            else (
                Path(self.settings.single_output_dir).expanduser()
                if self.settings.single_output_dir
                else default_single
            )
        )
        self._batch_output_dir = (
            Path(self.settings.batch_output_dir).expanduser()
            if self.settings.batch_output_dir
            else default_batch
        )

        # Background workers
        self._extraction_worker: ClipExtractionWorker | None = None
        self._inference_worker: ClipInferenceWorker | None = None

        # Playback timer (PreciseTimer for accurate real-timestamp playback)
        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.setInterval(12)
        self._play_timer.timeout.connect(self._on_play_tick)

        self.setWindowTitle("RoboMaster Video Player v2 · 热插拔模型验证工作台")
        self.resize(1380, 860)

        self._build_ui()
        self._bind_shortcuts()
        self.theme.apply_to_app()

        # Sync initial settings into panels
        self.extraction_panel.set_interval(self.settings.extract_interval)
        self.extraction_panel.set_single_dir(self._single_output_dir)
        self.extraction_panel.set_batch_dir(self._batch_output_dir)
        self.plugin_panel.set_cuda_available(self._cuda_available)
        self.plugin_panel.set_backend_preference(self._backend_pref)
        self.plugin_panel.set_thresholds(self.settings.conf_thres, self.settings.iou_thres)
        self.plugin_panel.overlay_switch.setChecked(self.settings.show_overlay)
        self.canvas.set_show_overlay(self.settings.show_overlay)

        self._refresh_plugin_ui()
        if initial_model is not None and initial_model.expanduser().is_file():
            self._extra_models.append(initial_model.expanduser().resolve())
            self._active_model_path = initial_model.expanduser().resolve()
        elif self.settings.last_model_path:
            last_m = Path(self.settings.last_model_path).expanduser()
            if last_m.is_file():
                self._extra_models.append(last_m.resolve())
                self._active_model_path = last_m.resolve()
        self._refresh_model_list(select_path=self._active_model_path)

        if initial_videos is not None and initial_videos.expanduser().exists():
            self.load_media_root(initial_videos)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(10)

        # Top MD3 Header Card
        header = Md3Card(self.theme, parent=central)
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        title = QLabel("Video Player v2", header)
        title.setStyleSheet("font-size: 16px; font-weight: 700; background: transparent;")
        header_row.addWidget(title)
        header_row.addWidget(
            Md3Badge("Creeper MD3 · Hot-Plug", self.theme, variant="primary", parent=header)
        )
        header_row.addSpacing(10)

        self.open_dir_btn = Md3Button(
            "打开目录 [Ctrl+O]", self.theme, variant="filled", compact=True, parent=header
        )
        self.open_dir_btn.clicked.connect(self._open_media_dialog)
        header_row.addWidget(self.open_dir_btn)

        self.batch_dialog_btn = Md3Button(
            "多视频批抽", self.theme, variant="tonal", compact=True, parent=header
        )
        self.batch_dialog_btn.clicked.connect(self.open_batch_extract_dialog)
        header_row.addWidget(self.batch_dialog_btn)

        self.plugin_mgr_btn = Md3Button(
            "插件管理", self.theme, variant="outlined", compact=True, parent=header
        )
        self.plugin_mgr_btn.clicked.connect(self.open_plugin_manager_dialog)
        header_row.addWidget(self.plugin_mgr_btn)

        self.reload_plugins_btn = Md3Button(
            "重载插件 [Ctrl+R]", self.theme, variant="outlined", compact=True, parent=header
        )
        self.reload_plugins_btn.clicked.connect(self.reload_plugins)
        header_row.addWidget(self.reload_plugins_btn)

        header_row.addStretch(1)

        self.theme_combo = QComboBox(header)
        for pack in THEME_PACKS.values():
            self.theme_combo.addItem(pack.display_name, pack.pack_id)
        for i in range(self.theme_combo.count()):
            if self.theme_combo.itemData(i) == self.theme.pack_id:
                self.theme_combo.setCurrentIndex(i)
                break
        self.theme_combo.currentIndexChanged.connect(self._on_theme_pack_selected)
        header_row.addWidget(self.theme_combo)

        self.mode_btn = Md3Button(
            "☀ 浅色" if self.theme.dark_mode else "☾ 深色",
            self.theme,
            variant="tonal",
            compact=True,
            parent=header,
        )
        self.mode_btn.clicked.connect(self.toggle_dark_mode)
        header_row.addWidget(self.mode_btn)

        self.help_btn = Md3Button(
            "帮助 [F1]", self.theme, variant="text", compact=True, parent=header
        )
        self.help_btn.clicked.connect(self.show_help)
        header_row.addWidget(self.help_btn)

        header.body_layout.addLayout(header_row)
        outer.addWidget(header)

        # 3-Column Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        splitter.setChildrenCollapsible(False)

        # Left: Library tree
        self.library_panel = LibraryPanel(self.theme, parent=splitter)
        self.library_panel.setMinimumWidth(220)
        self.library_panel.clip_selected.connect(self.open_clip)
        splitter.addWidget(self.library_panel)

        # Center: Canvas + TransportBar
        center = QWidget(splitter)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(10)

        self.canvas = VideoCanvas(
            self.theme,
            supported_model_exts=self.plugin_manager.supported_extensions(),
            parent=center,
        )
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.model_dropped.connect(self.load_model_file)
        self.canvas.media_dropped.connect(self.load_media_root)
        center_layout.addWidget(self.canvas, 1)

        self.transport_bar = TransportBar(self.theme, parent=center)
        self.transport_bar.play_pause_clicked.connect(self.toggle_playback)
        self.transport_bar.prev_frame_clicked.connect(lambda: self.step_frame(-1))
        self.transport_bar.next_frame_clicked.connect(lambda: self.step_frame(1))
        self.transport_bar.scrub_started.connect(self.pause_playback)
        self.transport_bar.seek_requested.connect(self.seek_to_frame)
        self.transport_bar.speed_changed.connect(self._on_speed_changed)
        self.transport_bar.exposure_changed.connect(self.canvas.set_exposure_ev)
        self.transport_bar.zoom_reset_requested.connect(self.canvas.reset_zoom)
        center_layout.addWidget(self.transport_bar)
        splitter.addWidget(center)

        # Right: Scrollable MD3 control cards
        right_scroll = QScrollArea(splitter)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(340)
        right_container = QWidget(right_scroll)
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(2, 0, 6, 0)
        right_layout.setSpacing(10)

        self.clip_info_panel = ClipInfoPanel(self.theme, parent=right_container)
        right_layout.addWidget(self.clip_info_panel)

        self.plugin_panel = PluginInferencePanel(self.theme, parent=right_container)
        self.plugin_panel.model_changed.connect(self._on_model_selected)
        self.plugin_panel.refresh_models_clicked.connect(self.refresh_models)
        self.plugin_panel.browse_model_clicked.connect(self._browse_model_dialog)
        self.plugin_panel.prev_model_clicked.connect(lambda: self.switch_model(-1))
        self.plugin_panel.next_model_clicked.connect(lambda: self.switch_model(1))
        self.plugin_panel.plugin_changed.connect(self._on_plugin_selected)
        self.plugin_panel.backend_changed.connect(self._on_backend_selected)
        self.plugin_panel.reload_plugins_clicked.connect(self.reload_plugins)
        self.plugin_panel.open_plugin_manager_clicked.connect(self.open_plugin_manager_dialog)
        self.plugin_panel.thresholds_changed.connect(self._on_thresholds_changed)
        self.plugin_panel.overlay_toggled.connect(self._on_overlay_toggled)
        self.plugin_panel.toggle_inference_clicked.connect(self.toggle_clip_inference)
        right_layout.addWidget(self.plugin_panel)

        self.extraction_panel = ExtractionPanel(self.theme, parent=right_container)
        self.extraction_panel.save_single_clicked.connect(self.save_current_frame)
        self.extraction_panel.toggle_batch_clicked.connect(self.toggle_clip_extraction)
        self.extraction_panel.pick_single_dir_clicked.connect(self._pick_single_dir)
        self.extraction_panel.pick_batch_dir_clicked.connect(self._pick_batch_dir)
        self.extraction_panel.open_multi_batch_clicked.connect(self.open_batch_extract_dialog)
        self.extraction_panel.export_label_v2_clicked.connect(self.export_current_label_v2)
        right_layout.addWidget(self.extraction_panel)

        right_layout.addStretch(1)
        right_scroll.setWidget(right_container)
        splitter.addWidget(right_scroll)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([240, 790, 360])
        outer.addWidget(splitter, 1)

        # Install event filter on spinboxes so single-letter hotkeys work smoothly
        for spin in (
            self.transport_bar.frame_spin,
            self.extraction_panel.custom_interval_spin,
            self.plugin_panel.conf_spin,
            self.plugin_panel.iou_spin,
        ):
            spin.installEventFilter(self)

        self.statusBar().showMessage("就绪 · 按 Ctrl+O 打开录像/视频目录，或直接拖入模型文件")

    def _bind_shortcuts(self) -> None:
        self._shortcuts: list[QShortcut] = []
        bindings = [
            ("Ctrl+O", self._open_media_dialog),
            ("Ctrl+R", self.reload_plugins),
            ("F1", self.show_help),
            ("Space", lambda: self._guard_text_input(self.toggle_playback)),
            ("A", lambda: self._guard_text_input(lambda: self.step_frame(-1))),
            ("D", lambda: self._guard_text_input(lambda: self.step_frame(1))),
            ("W", lambda: self._guard_text_input(lambda: self.navigate_clip(-1))),
            ("S", lambda: self._guard_text_input(lambda: self.navigate_clip(1))),
            ("Shift+W", lambda: self._guard_text_input(lambda: self.navigate_folder(-1))),
            ("Shift+S", lambda: self._guard_text_input(lambda: self.navigate_folder(1))),
            ("J", lambda: self._guard_text_input(self.save_current_frame)),
            ("K", lambda: self._guard_text_input(self.toggle_clip_extraction)),
            ("F", lambda: self._guard_text_input(self.toggle_clip_inference)),
            ("E", lambda: self._guard_text_input(self.toggle_overlay)),
            ("[", lambda: self._guard_text_input(lambda: self.switch_model(-1))),
            ("]", lambda: self._guard_text_input(lambda: self.switch_model(1))),
        ]
        for seq, handler in bindings:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

    def _guard_text_input(self, fn: object) -> None:
        focused = self.focusWidget()
        if isinstance(focused, QLineEdit) and not isinstance(focused.parent(), QSpinBox):
            return
        if callable(fn):
            fn()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            key = event.key()
            mods = event.modifiers()
            if mods == Qt.KeyboardModifier.NoModifier:
                action_map = {
                    Qt.Key.Key_Space: self.toggle_playback,
                    Qt.Key.Key_A: lambda: self.step_frame(-1),
                    Qt.Key.Key_D: lambda: self.step_frame(1),
                    Qt.Key.Key_W: lambda: self.navigate_clip(-1),
                    Qt.Key.Key_S: lambda: self.navigate_clip(1),
                    Qt.Key.Key_J: self.save_current_frame,
                    Qt.Key.Key_K: self.toggle_clip_extraction,
                    Qt.Key.Key_F: self.toggle_clip_inference,
                    Qt.Key.Key_E: self.toggle_overlay,
                    Qt.Key.Key_BracketLeft: lambda: self.switch_model(-1),
                    Qt.Key.Key_BracketRight: lambda: self.switch_model(1),
                }
                handler = action_map.get(key)
                if handler is not None:
                    handler()
                    return True
            elif mods == Qt.KeyboardModifier.ShiftModifier:
                if key == Qt.Key.Key_W:
                    self.navigate_folder(-1)
                    return True
                if key == Qt.Key.Key_S:
                    self.navigate_folder(1)
                    return True
        return super().eventFilter(watched, event)

    # ---- Theme Controls ----

    def _on_theme_pack_selected(self) -> None:
        pack_id = self.theme_combo.currentData()
        if isinstance(pack_id, str):
            self.theme.set_pack(pack_id)
            self.settings.theme_pack = pack_id

    def toggle_dark_mode(self) -> None:
        is_dark = self.theme.toggle_dark_mode()
        self.settings.dark_mode = is_dark
        self.mode_btn.setText("☀ 浅色" if is_dark else "☾ 深色")

    # ---- Media Library & Clip Lifecycle ----

    def _open_media_dialog(self) -> None:
        start = str(
            self._source_root or self.settings.last_video_dir or default_videos_dir() or Path.cwd()
        )
        chosen = QFileDialog.getExistingDirectory(self, "选择录像或视频根目录", start)
        if chosen:
            self.load_media_root(Path(chosen))

    def load_media_root(self, path: Path) -> None:
        try:
            root, clips = discover_clips(path)
        except Exception as exc:
            QMessageBox.critical(self, "打开目录失败", str(exc))
            return

        self._source_root = root
        self.settings.last_video_dir = str(root)
        if not self._custom_single_output:
            s_dir, _ = default_output_dirs(root)
            self._single_output_dir = s_dir
            self.extraction_panel.set_single_dir(s_dir)
        if not self._custom_batch_output:
            _, b_dir = default_output_dirs(root)
            self._batch_output_dir = b_dir
            self.extraction_panel.set_batch_dir(b_dir)

        self.library_panel.set_clips(clips)
        if not clips:
            self._close_current_source()
            self.statusBar().showMessage(f"目录 {root} 下未找到任何 RAW/CSV 录像或常见视频")
            return
        self.open_clip(clips[0])
        self.library_panel.select_clip(clips[0], emit=False)

    def _stop_clip_workers(self) -> None:
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            self._extraction_worker.request_cancel()
            self._extraction_worker.wait(5000)
        self._extraction_worker = None
        self.extraction_panel.set_running(False)

        if self._inference_worker is not None and self._inference_worker.isRunning():
            self._inference_worker.request_cancel()
            self._inference_worker.wait(5000)
        self._inference_worker = None

    def _close_current_source(self) -> None:
        self.pause_playback()
        self._stop_clip_workers()
        if self._source is not None:
            self._source.close()
            self._source = None
        self._current_clip = None
        self._current_frame_bgr = None
        self._current_index = 0
        self._active_cache_key = None
        self.canvas.set_frame(None, reset_zoom=True)
        self.canvas.set_prediction(None)
        self.clip_info_panel.set_source(None)
        self.transport_bar.set_clip_limits(0, 0.0)
        self.plugin_panel.set_inference_state(running=False, completed=0, total=0)

    def open_clip(self, clip: MediaClipInfo) -> None:
        self.pause_playback()
        self._stop_clip_workers()
        try:
            new_source = open_video_source(clip.path)
        except Exception as exc:
            QMessageBox.critical(self, "无法打开录像/视频", f"{clip.display_name}\n{exc}")
            return

        if self._source is not None:
            self._source.close()
        self._source = new_source
        self._current_clip = clip
        self._current_index = 0

        self.clip_info_panel.set_source(new_source)
        total_sec = new_source.times[-1] if new_source.times else 0.0
        self.transport_bar.set_clip_limits(len(new_source), total_sec)
        self._sync_active_cache_key()
        self._display_frame(0, reset_zoom=True)
        self.statusBar().showMessage(
            f"已打开：{clip.relative_path.as_posix()} ({len(new_source)} 帧)"
        )

    def navigate_clip(self, delta: int) -> None:
        nxt = self.library_panel.step_clip(self._current_clip, delta)
        if nxt is not None:
            self.library_panel.select_clip(nxt, emit=False)
            self.open_clip(nxt)

    def navigate_folder(self, delta: int) -> None:
        nxt = self.library_panel.step_folder(self._current_clip, delta)
        if nxt is not None:
            self.library_panel.select_clip(nxt, emit=False)
            self.open_clip(nxt)

    # ---- Playback & Stepping ----

    def _display_frame(self, index: int, *, reset_zoom: bool = False) -> None:
        if self._source is None or len(self._source) == 0:
            return
        clamped = min(max(int(index), 0), len(self._source) - 1)
        try:
            frame = self._source.read_frame(clamped)
        except Exception as exc:
            self.pause_playback()
            self.statusBar().showMessage(f"读取第 {clamped + 1} 帧失败：{exc}")
            return

        self._current_index = clamped
        self._current_frame_bgr = frame
        self.canvas.set_frame(frame, reset_zoom=reset_zoom)
        sec = self._source.times[clamped] if clamped < len(self._source.times) else 0.0
        self.transport_bar.set_position(clamped, sec)
        self._refresh_current_overlay()

    def seek_to_frame(self, index: int) -> None:
        if self._source is None:
            return
        self._display_frame(index, reset_zoom=False)
        if self._playing:
            self._play_anchor_wall = monotonic()
            self._play_anchor_media = self._source.times[self._current_index]

    def step_frame(self, delta: int) -> None:
        if self._source is None:
            return
        self.pause_playback()
        self._display_frame(self._current_index + delta, reset_zoom=False)

    def toggle_playback(self) -> None:
        if self._source is None or len(self._source) == 0:
            return
        if self._playing:
            self.pause_playback()
            return
        if self._current_index >= len(self._source) - 1:
            self._display_frame(0, reset_zoom=False)
        self._playing = True
        self._play_anchor_wall = monotonic()
        self._play_anchor_media = self._source.times[self._current_index]
        self.transport_bar.set_playing(True)
        self._play_timer.start()

    def pause_playback(self) -> None:
        if self._playing:
            self._playing = False
            self._play_timer.stop()
            self.transport_bar.set_playing(False)

    def _on_speed_changed(self, speed: float) -> None:
        self._speed = max(0.05, float(speed))
        if self._playing and self._source is not None:
            self._play_anchor_wall = monotonic()
            self._play_anchor_media = self._source.times[self._current_index]

    def _on_play_tick(self) -> None:
        if not self._playing or self._source is None:
            return
        elapsed = (monotonic() - self._play_anchor_wall) * self._speed
        target_t = self._play_anchor_media + elapsed
        nxt = frame_index_at_time(self._source.times, target_t)
        if nxt != self._current_index:
            self._display_frame(nxt, reset_zoom=False)
        if nxt >= len(self._source) - 1:
            self.pause_playback()

    def _on_canvas_zoom_changed(self, zoom: float) -> None:
        self.transport_bar.set_zoom(zoom)

    # ---- Extraction & Label Bridge ----

    def _pick_single_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择单帧抽帧输出目录", str(self._single_output_dir)
        )
        if chosen:
            self._single_output_dir = Path(chosen)
            self._custom_single_output = True
            self.settings.single_output_dir = chosen
            self.extraction_panel.set_single_dir(self._single_output_dir)

    def _pick_batch_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择间隔批量抽帧输出目录", str(self._batch_output_dir)
        )
        if chosen:
            self._batch_output_dir = Path(chosen)
            self._custom_batch_output = True
            self.settings.batch_output_dir = chosen
            self.extraction_panel.set_batch_dir(self._batch_output_dir)

    def save_current_frame(self) -> None:
        if self._source is None or self._current_frame_bgr is None:
            return
        self.pause_playback()
        try:
            res = save_single_frame(
                self._source,
                self._current_index,
                self._current_frame_bgr,
                source_root=self._source_root,
                output_root=self._single_output_dir,
                policy=ExtractionPolicy(interval=1, image_format="png", overwrite=False),
            )
        except Exception as exc:
            QMessageBox.critical(self, "保存当前帧失败", str(exc))
            return

        if res.written:
            self.statusBar().showMessage(f"已保存原始帧：{res.output_path}")
        else:
            self.statusBar().showMessage(f"已跳过（文件已存在且非空）：{res.output_path}")

    def toggle_clip_extraction(self) -> None:
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            self._extraction_worker.request_cancel()
            self.statusBar().showMessage("正在停止间隔批量抽帧...")
            return
        if self._source is None:
            return

        interval = self.extraction_panel.current_interval()
        self.settings.extract_interval = interval
        policy = ExtractionPolicy(
            interval=interval,
            image_format="png",
            overwrite=True,
            preserve_hierarchy=True,
        )
        worker = ClipExtractionWorker(
            self._source,
            source_root=self._source_root,
            output_root=self._batch_output_dir,
            policy=policy,
            parent=self,
        )
        worker.progress.connect(self.extraction_panel.set_progress)
        worker.finished_summary.connect(self._on_clip_extraction_finished)
        worker.failed.connect(self._on_clip_extraction_failed)
        self._extraction_worker = worker
        self.extraction_panel.set_running(True)
        worker.start()
        self.statusBar().showMessage(f"开始按每 {interval} 帧批量抽帧 -> {self._batch_output_dir}")

    def _on_clip_extraction_finished(self, written: int, skipped: int, cancelled: bool) -> None:
        self._extraction_worker = None
        self.extraction_panel.set_running(False)
        tag = "已停止" if cancelled else "已完成"
        self.statusBar().showMessage(
            f"批量抽帧{tag}：写入 {written} 帧，跳过 {skipped} 帧 -> {self._batch_output_dir}"
        )

    def _on_clip_extraction_failed(self, msg: str) -> None:
        self._extraction_worker = None
        self.extraction_panel.set_running(False)
        QMessageBox.critical(self, "批量抽帧失败", msg)

    def export_current_label_v2(self) -> None:
        if self._source is None or self._current_frame_bgr is None:
            return
        self.pause_playback()
        pred = self._current_prediction()
        plugin_id = (
            self._active_cache_key.plugin_id
            if self._active_cache_key is not None
            else self._active_plugin_id
        )
        data_dir = default_data_dir()
        corpus_dir = (data_dir / "workspace" / "corpus") if data_dir is not None else None
        if corpus_dir is not None and corpus_dir.is_dir():
            images_dir = corpus_dir
            labels_dir = None
            same_dir = True
        else:
            images_dir = self._single_output_dir / "label_v2_export" / "images"
            labels_dir = self._single_output_dir / "label_v2_export" / "labels"
            same_dir = False
        try:
            img_path, lbl_path = export_frame_with_label_v2(
                self._source,
                self._current_index,
                self._current_frame_bgr,
                pred,
                source_root=self._source_root,
                images_root=images_dir,
                labels_root=labels_dir,
                same_dir_sidecar=same_dir,
                plugin_id=plugin_id,
                overwrite=True,
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出 label_tool_v2 样本失败", str(exc))
            return
        self.statusBar().showMessage(f"已导出 v2 样本：{img_path.name} + {lbl_path.name}")

    def open_batch_extract_dialog(self) -> None:
        dlg = BatchExtractDialog(
            self.theme,
            initial_input=self._source_root,
            initial_output=self._batch_output_dir,
            parent=self,
        )
        dlg.exec()

    # ---- Hot-Pluggable Plugins & Inference ----

    def _refresh_plugin_ui(self) -> None:
        plugins = self.plugin_manager.list_plugins()
        failed_count = sum(1 for r in self.plugin_manager.list_records() if not r.loaded)
        self.plugin_panel.set_plugins(
            plugins,
            selected_id=self._active_plugin_id,
            failed_count=failed_count,
        )
        self.canvas.set_supported_model_extensions(self.plugin_manager.supported_extensions())

    def _refresh_model_list(self, *, select_path: Path | None = None) -> list[Path]:
        model_dirs = [Path(d) for d in self.settings.model_dirs if d.strip()]
        catalog = discover_model_catalog(
            model_dirs,
            extra_models=self._extra_models,
            supported_extensions=self.plugin_manager.supported_extensions(),
            prefer_cuda=self._cuda_available,
        )
        models = [entry.path for entry in catalog]
        chosen = select_path if select_path in models else (models[0] if models else None)
        self._active_model_path = chosen
        self.plugin_panel.set_models(catalog, current=chosen)
        self._sync_active_cache_key()
        self._refresh_current_overlay()
        return models

    def refresh_models(self) -> None:
        """Re-scan configured model directories (including releases/) and report discovered counts."""
        model_dirs = [Path(d) for d in self.settings.model_dirs if d.strip()]
        catalog = discover_model_catalog(
            model_dirs,
            extra_models=self._extra_models,
            supported_extensions=self.plugin_manager.supported_extensions(),
            prefer_cuda=self._cuda_available,
        )
        models = [entry.path for entry in catalog]
        chosen = (
            self._active_model_path
            if self._active_model_path in models
            else (models[0] if models else None)
        )
        self._active_model_path = chosen
        self.plugin_panel.set_models(catalog, current=chosen)
        self._sync_active_cache_key()
        self._refresh_current_overlay()
        release_count = sum(1 for entry in catalog if entry.is_release)
        self.statusBar().showMessage(
            f"已刷新模型目录：共 {len(catalog)} 个模型（含 {release_count} 个 Release）"
        )

    def reload_plugins(self) -> None:
        if self._inference_worker is not None and self._inference_worker.isRunning():
            self._inference_worker.request_cancel()
            self._inference_worker.wait(5000)
            self._inference_worker = None

        records = self.plugin_manager.reload_plugins()
        self.inference_service.invalidate_after_plugin_reload()
        self._refresh_plugin_ui()
        self._refresh_model_list(select_path=self._active_model_path)
        ok_cnt = sum(1 for r in records if r.loaded)
        fail_cnt = len(records) - ok_cnt
        msg = f"已热重载插件：{ok_cnt} 个可用"
        if fail_cnt:
            msg += f"，{fail_cnt} 个失败已隔离（点击「插件管理」查看详情）"
        self.statusBar().showMessage(msg)

    def open_plugin_manager_dialog(self) -> None:
        dlg = PluginManagerDialog(self.theme, self.plugin_manager, parent=self)
        dlg.plugins_reloaded.connect(self._on_dialog_plugins_reloaded)
        dlg.plugin_dir_added.connect(self._on_plugin_dir_added)
        dlg.model_dir_added.connect(self._on_model_dir_added)
        dlg.exec()

    def _on_dialog_plugins_reloaded(self) -> None:
        self.inference_service.invalidate_after_plugin_reload()
        self._refresh_plugin_ui()
        self._refresh_model_list(select_path=self._active_model_path)

    def _on_plugin_dir_added(self, directory: Path) -> None:
        text = str(directory)
        if text not in self.settings.plugin_dirs:
            self.settings.plugin_dirs.append(text)
        self.plugin_manager.set_plugin_dirs([Path(p) for p in self.settings.plugin_dirs])
        self._on_dialog_plugins_reloaded()

    def _on_model_dir_added(self, directory: Path) -> None:
        text = str(directory)
        if text not in self.settings.model_dirs:
            self.settings.model_dirs.append(text)
        self._refresh_model_list(select_path=self._active_model_path)

    def _browse_model_dialog(self) -> None:
        exts = " ".join(f"*{ext}" for ext in sorted(self.plugin_manager.supported_extensions()))
        data_dir = default_data_dir()
        shared_releases = (data_dir / "models" / "releases") if data_dir is not None else None
        shared_models = (data_dir / "models") if data_dir is not None else None
        default_dir = (
            self._active_model_path.parent
            if self._active_model_path is not None
            else (
                shared_releases
                if shared_releases is not None and shared_releases.is_dir()
                else (
                    shared_models
                    if shared_models is not None and shared_models.is_dir()
                    else Path.cwd()
                )
            )
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重文件", str(default_dir), f"模型文件 ({exts});;所有文件 (*)"
        )
        if chosen:
            self.load_model_file(Path(chosen))

    def load_model_file(self, model_path: Path) -> None:
        try:
            resolved = model_path.expanduser().resolve(strict=True)
        except OSError as exc:
            QMessageBox.warning(self, "模型文件无效", str(exc))
            return
        if resolved not in self._extra_models:
            self._extra_models.insert(0, resolved)
        self._active_model_path = resolved
        self.settings.last_model_path = str(resolved)
        self._refresh_model_list(select_path=resolved)
        self.statusBar().showMessage(f"已选择模型：{resolved.name}（按 F 开始识别）")

    def switch_model(self, delta: int) -> None:
        switched = self.plugin_panel.step_model(delta)
        if switched is not None:
            self._on_model_selected(switched)

    def _on_model_selected(self, model_path: object) -> None:
        if self._inference_worker is not None and self._inference_worker.isRunning():
            self._inference_worker.request_cancel()
            self._inference_worker.wait(5000)
            self._inference_worker = None
        self._active_model_path = model_path if isinstance(model_path, Path) else None
        if self._active_model_path is not None:
            self.settings.last_model_path = str(self._active_model_path)
            label = self.plugin_panel.current_model_label() or self._active_model_path.name
            self.statusBar().showMessage(f"当前模型：{label}")
        self._sync_active_cache_key()
        self._refresh_current_overlay()

    def _on_plugin_selected(self, plugin_id: str) -> None:
        self._active_plugin_id = plugin_id or "auto"
        self.settings.active_plugin_id = self._active_plugin_id
        self._sync_active_cache_key()
        self._refresh_current_overlay()

    def _on_backend_selected(self, pref: str) -> None:
        self._backend_pref = pref or "auto"
        self.settings.backend_preference = self._backend_pref
        if (
            self._backend_pref == "onnxruntime"
            and self._active_model_path is not None
            and self._active_model_path.suffix.lower() == ".xml"
        ):
            sibling_onnx = self._active_model_path.with_suffix(".onnx")
            if sibling_onnx.is_file():
                self.load_model_file(sibling_onnx)
                self.statusBar().showMessage(
                    f"已自动切换到同名 ONNX 模型以启用 ONNX Runtime / CUDA：{sibling_onnx.name}"
                )

    def _on_thresholds_changed(self, conf: float, iou: float) -> None:
        self.settings.conf_thres = conf
        self.settings.iou_thres = iou
        self._sync_active_cache_key()
        self._refresh_current_overlay()

    def _on_overlay_toggled(self, visible: bool) -> None:
        self.settings.show_overlay = visible
        self.canvas.set_show_overlay(visible)

    def toggle_overlay(self) -> None:
        self.plugin_panel.overlay_switch.click()

    def _resolve_effective_plugin_id(self) -> str | None:
        if self._active_model_path is None or not self._active_model_path.is_file():
            return None
        if self._active_plugin_id and self._active_plugin_id != "auto":
            return self._active_plugin_id
        handle = self.inference_service.active_handle
        try:
            sig = ModelSignature.from_path(self._active_model_path)
        except OSError:
            return None
        if (
            handle is not None
            and handle.model_sig == sig
            and handle.plugin_epoch == self.plugin_manager.reload_epoch
        ):
            return handle.plugin.manifest.plugin_id
        try:
            plugin, _ = self.plugin_manager.resolve_plugin(
                self._active_model_path, explicit_plugin_id="auto"
            )
            return plugin.manifest.plugin_id
        except Exception:
            return None

    def _sync_active_cache_key(self) -> None:
        if self._source is None or self._active_model_path is None:
            self._active_cache_key = None
            self.plugin_panel.set_inference_state(running=False, completed=0, total=0)
            return

        pid = self._resolve_effective_plugin_id()
        if pid is None:
            self._active_cache_key = None
            self.plugin_panel.set_inference_state(
                running=False, completed=0, total=len(self._source)
            )
            return

        try:
            key = self.inference_service.make_cache_key(
                self._source,
                self._active_model_path,
                plugin_id=pid,
                conf_thres=self.plugin_panel.conf_spin.value(),
                iou_thres=self.plugin_panel.iou_spin.value(),
            )
        except OSError:
            self._active_cache_key = None
            return

        self._active_cache_key = key
        stats = self.inference_service.stats_for(key, len(self._source))
        running = bool(self._inference_worker is not None and self._inference_worker.isRunning())
        self.plugin_panel.set_inference_state(
            running=running,
            completed=stats.completed_frames,
            total=stats.total_frames,
        )
        if stats.completed_frames > 0:
            handle = self.inference_service.active_handle
            backend_txt = handle.session.backend_name if handle is not None else pid
            self.plugin_panel.set_runtime_status(
                backend_txt,
                f"{stats.mean_ms:.1f} ms (p95 {stats.p95_ms:.1f})",
                active=True,
            )
        else:
            self.plugin_panel.set_runtime_status(f"就绪 · {pid}", "-- ms", active=False)

    def _current_prediction(self) -> FramePrediction | None:
        if self._active_cache_key is None:
            return None
        return self.inference_service.get_prediction_at(self._active_cache_key, self._current_index)

    def _refresh_current_overlay(self) -> None:
        self.canvas.set_prediction(
            self._current_prediction(),
            color_names=self._active_color_names,
            class_names=self._active_class_names,
        )

    def toggle_clip_inference(self) -> None:
        if self._inference_worker is not None and self._inference_worker.isRunning():
            self._inference_worker.request_cancel()
            self.statusBar().showMessage("正在停止模型识别...")
            return

        if self._source is None:
            self.statusBar().showMessage("请先打开录像或视频后再运行识别")
            return
        if self._active_model_path is None or not self._active_model_path.is_file():
            self._browse_model_dialog()
            if self._active_model_path is None:
                return

        self._sync_active_cache_key()
        restart = False
        if self._active_cache_key is not None:
            cached = self.inference_service.get_cached_predictions(self._active_cache_key)
            if cached is not None and len(cached) >= len(self._source):
                restart = True

        options = PluginRuntimeOptions(backend_preference=self._backend_pref)
        worker = ClipInferenceWorker(
            self.inference_service,
            self._source,
            self._active_model_path,
            explicit_plugin_id=self._active_plugin_id,
            options=options,
            conf_thres=self.plugin_panel.conf_spin.value(),
            iou_thres=self.plugin_panel.iou_spin.value(),
            restart=restart,
            parent=self,
        )
        worker.session_ready.connect(self._on_inference_session_ready)
        worker.batch_ready.connect(self._on_inference_batch_ready)
        worker.failed.connect(self._on_inference_failed)
        worker.finished.connect(self._on_inference_finished)
        self._inference_worker = worker
        completed = (
            0
            if restart or self._active_cache_key is None
            else len(self.inference_service.get_cached_predictions(self._active_cache_key) or [])
        )
        self.plugin_panel.set_inference_state(
            running=True, completed=completed, total=len(self._source)
        )
        worker.start()
        self.statusBar().showMessage(f"正在加载并推理：{self._active_model_path.name}...")

    def _on_inference_session_ready(self, handle: object, key: object) -> None:
        if isinstance(handle, ActiveSessionHandle) and isinstance(key, InferenceCacheKey):
            self._active_cache_key = key
            self._active_class_names = handle.session.class_names
            self._active_color_names = handle.session.color_names
            self.plugin_panel.set_runtime_status(
                f"{handle.session.backend_name} · {handle.plugin.manifest.display_name}",
                "推理中...",
                active=True,
            )

    def _on_inference_batch_ready(self, key: object, _batch: object) -> None:
        if not isinstance(key, InferenceCacheKey) or self._source is None:
            return
        self._active_cache_key = key
        stats = self.inference_service.stats_for(key, len(self._source))
        self.plugin_panel.set_inference_state(
            running=True,
            completed=stats.completed_frames,
            total=stats.total_frames,
        )
        handle = self.inference_service.active_handle
        backend_txt = handle.session.backend_name if handle is not None else key.plugin_id
        self.plugin_panel.set_runtime_status(
            backend_txt,
            f"{stats.mean_ms:.1f} ms (p95 {stats.p95_ms:.1f})",
            active=True,
        )
        self._refresh_current_overlay()

    def _on_inference_failed(self, msg: str) -> None:
        self.statusBar().showMessage(f"模型识别失败：{msg}")
        QMessageBox.critical(self, "模型识别失败", msg)

    def _on_inference_finished(self) -> None:
        self._inference_worker = None
        if self._source is not None and self._active_cache_key is not None:
            stats = self.inference_service.stats_for(self._active_cache_key, len(self._source))
            self.plugin_panel.set_inference_state(
                running=False,
                completed=stats.completed_frames,
                total=stats.total_frames,
            )
            self._refresh_current_overlay()
            self.statusBar().showMessage(
                f"识别进度 {stats.completed_frames}/{stats.total_frames} 帧 · "
                f"均值 {stats.mean_ms:.1f} ms · 共检出 {stats.total_detections} 个目标"
            )
        else:
            self.plugin_panel.set_inference_state(running=False, completed=0, total=0)

    # ---- Help & Graceful Shutdown ----

    def show_help(self) -> None:
        HelpDialog(self.theme, parent=self).exec()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.pause_playback()
        self._stop_clip_workers()
        if self._source is not None:
            self._source.close()
            self._source = None
        self.inference_service.close_active_session()
        try:
            self._settings_service.save(self.settings)
        except Exception as exc:
            logger.warning("保存配置文件失败: %s", exc)
        super().closeEvent(event)
