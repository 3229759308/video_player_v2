"""MD3 playback transport bar (timeline slider, step A/D, speed, preview exposure EV, zoom badge)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QWidget

from ...domain.timeline import format_timecode
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Badge, Md3Button, Md3Card, Md3Slider

PLAYBACK_SPEEDS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


class TransportBar(Md3Card):
    """Material Design 3 bottom playback transport, speed, exposure preview, and zoom controls."""

    play_pause_clicked = Signal()
    prev_frame_clicked = Signal()
    next_frame_clicked = Signal()
    seek_requested = Signal(int)  # 0-based frame index
    scrub_started = Signal()
    speed_changed = Signal(float)
    exposure_changed = Signal(float)  # EV 0.0..5.0
    zoom_reset_requested = Signal()

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(theme, parent=parent)
        self._suppress_seek = False
        self._total_frames = 0
        self._total_seconds = 0.0

        # Row 1: Timeline MD3 slider + timecode
        timeline_row = QHBoxLayout()
        timeline_row.setSpacing(10)
        self.timeline_slider = Md3Slider(theme, minimum=0, maximum=0, value=0, parent=self)
        self.timeline_slider.slider_pressed.connect(self.scrub_started.emit)
        self.timeline_slider.value_changed.connect(self._on_slider_value_changed)
        timeline_row.addWidget(self.timeline_slider, 1)

        self.timecode_label = QLabel("00:00.000 / 00:00.000", self)
        self.timecode_label.setMinimumWidth(148)
        self.timecode_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        timeline_row.addWidget(self.timecode_label)
        self.body_layout.addLayout(timeline_row)

        # Row 2: Controls
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        self.prev_btn = Md3Button("◀ 上一帧 [A]", theme, variant="tonal", compact=True, parent=self)
        self.prev_btn.clicked.connect(self.prev_frame_clicked.emit)
        ctrl_row.addWidget(self.prev_btn)

        self.play_btn = Md3Button(
            "▶ 播放 [Space]", theme, variant="filled", compact=True, parent=self
        )
        self.play_btn.clicked.connect(self.play_pause_clicked.emit)
        ctrl_row.addWidget(self.play_btn)

        self.next_btn = Md3Button("下一帧 [D] ▶", theme, variant="tonal", compact=True, parent=self)
        self.next_btn.clicked.connect(self.next_frame_clicked.emit)
        ctrl_row.addWidget(self.next_btn)

        self.frame_spin = QSpinBox(self)
        self.frame_spin.setMinimum(1)
        self.frame_spin.setMaximum(1)
        self.frame_spin.setMinimumWidth(84)
        self.frame_spin.setToolTip("当前帧号（1 开始），可直接输入跳转")
        self.frame_spin.valueChanged.connect(self._on_spin_changed)
        ctrl_row.addWidget(self.frame_spin)

        self.total_frames_label = QLabel("/ 0", self)
        ctrl_row.addWidget(self.total_frames_label)

        self.speed_combo = QComboBox(self)
        for speed in PLAYBACK_SPEEDS:
            self.speed_combo.addItem(f"{speed:g}x", speed)
        self.speed_combo.setCurrentIndex(PLAYBACK_SPEEDS.index(1.0))
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self.speed_combo.setToolTip("按录像真实时间戳倍速播放")
        ctrl_row.addWidget(self.speed_combo)

        ctrl_row.addSpacing(8)
        ctrl_row.addWidget(QLabel("预览曝光", self))

        self.exposure_slider = Md3Slider(theme, minimum=0, maximum=50, value=0, parent=self)
        self.exposure_slider.setFixedWidth(120)
        self.exposure_slider.setToolTip(
            "仅用于画布预览提亮（0.0–5.0 EV），不影响抽帧保存与模型推理"
        )
        self.exposure_slider.value_changed.connect(self._on_exposure_changed)
        ctrl_row.addWidget(self.exposure_slider)

        self.exposure_label = QLabel("+0.0 EV", self)
        self.exposure_label.setMinimumWidth(54)
        ctrl_row.addWidget(self.exposure_label)

        ctrl_row.addStretch(1)

        self.zoom_badge = Md3Badge("100%", theme, variant="primary", parent=self)
        self.zoom_badge.setToolTip("双击画布或点击此处重置缩放到 100%")
        self.zoom_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_badge.mousePressEvent = self._on_zoom_badge_click  # type: ignore[method-assign]
        ctrl_row.addWidget(self.zoom_badge)

        self.body_layout.addLayout(ctrl_row)
        self.set_clip_limits(0, 0.0)

    def set_clip_limits(self, total_frames: int, total_seconds: float) -> None:
        self._total_frames = max(0, int(total_frames))
        self._total_seconds = max(0.0, float(total_seconds))
        has_frames = self._total_frames > 0
        self._suppress_seek = True
        try:
            self.timeline_slider.setRange(0, max(0, self._total_frames - 1))
            self.timeline_slider.setValue(0)
            self.timeline_slider.setEnabled(has_frames)
            self.frame_spin.setRange(1, max(1, self._total_frames))
            self.frame_spin.setValue(1)
            self.frame_spin.setEnabled(has_frames)
            self.prev_btn.setEnabled(has_frames)
            self.play_btn.setEnabled(has_frames)
            self.next_btn.setEnabled(has_frames)
            self.total_frames_label.setText(f"/ {self._total_frames}")
            self.timecode_label.setText(
                f"{format_timecode(0.0)} / {format_timecode(self._total_seconds)}"
            )
        finally:
            self._suppress_seek = False

    def set_position(self, frame_index: int, current_seconds: float) -> None:
        self._suppress_seek = True
        try:
            self.timeline_slider.setValue(frame_index)
            self.frame_spin.setValue(frame_index + 1)
            self.timecode_label.setText(
                f"{format_timecode(current_seconds)} / {format_timecode(self._total_seconds)}"
            )
        finally:
            self._suppress_seek = False

    def set_playing(self, playing: bool) -> None:
        self.play_btn.setText("⏸ 暂停 [Space]" if playing else "▶ 播放 [Space]")

    def set_zoom(self, zoom: float) -> None:
        self.zoom_badge.setText(f"{round(zoom * 100)}%")

    def current_speed(self) -> float:
        data = self.speed_combo.currentData()
        return float(data) if isinstance(data, float | int) else 1.0

    def _on_slider_value_changed(self, value: int) -> None:
        if not self._suppress_seek:
            self.seek_requested.emit(value)

    def _on_spin_changed(self, value: int) -> None:
        if not self._suppress_seek:
            self.seek_requested.emit(max(0, value - 1))

    def _on_speed_changed(self) -> None:
        self.speed_changed.emit(self.current_speed())

    def _on_exposure_changed(self, raw: int) -> None:
        ev = raw / 10.0
        self.exposure_label.setText(f"+{ev:.1f} EV")
        self.exposure_changed.emit(ev)

    def _on_zoom_badge_click(self, event: object) -> None:
        del event
        self.zoom_reset_requested.emit()
