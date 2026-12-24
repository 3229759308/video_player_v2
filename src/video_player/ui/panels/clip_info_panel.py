"""MD3 card displaying open clip metadata and RAW truncation warnings."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ...domain.models import MediaKind
from ...domain.ports import VideoSource
from ...domain.timeline import format_timecode
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Badge, Md3Card


class ClipInfoPanel(Md3Card):
    """Displays media resolution, FPS, frame count, duration, and truncated RAW warnings."""

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(theme, title="当前录像信息", parent=parent)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        self.kind_badge = Md3Badge("未打开", theme, variant="neutral", parent=self)
        self.res_badge = Md3Badge("-", theme, variant="secondary", parent=self)
        self.fps_badge = Md3Badge("-", theme, variant="tertiary", parent=self)
        badge_row.addWidget(self.kind_badge)
        badge_row.addWidget(self.res_badge)
        badge_row.addWidget(self.fps_badge)
        badge_row.addStretch(1)
        self.body_layout.addLayout(badge_row)

        self.summary_label = QLabel("请按 Ctrl+O 打开录像/视频目录", self)
        self.summary_label.setWordWrap(True)
        self.body_layout.addWidget(self.summary_label)

        self.warning_badge = Md3Badge("", theme, variant="error", parent=self)
        self.warning_badge.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.warning_badge.setVisible(False)
        self.body_layout.addWidget(self.warning_badge)

    def set_source(self, source: VideoSource | None) -> None:
        if source is None:
            self.kind_badge.setText("未打开")
            self.kind_badge.set_variant("neutral")
            self.res_badge.setText("-")
            self.fps_badge.setText("-")
            self.summary_label.setText("请按 Ctrl+O 打开录像/视频目录")
            self.warning_badge.setVisible(False)
            return

        kind_text = "Bayer RAW/CSV" if source.kind == MediaKind.RAW_CSV else "标准视频"
        self.kind_badge.setText(kind_text)
        self.kind_badge.set_variant("primary" if source.kind == MediaKind.RAW_CSV else "tertiary")
        self.res_badge.setText(f"{source.width} × {source.height}")
        self.fps_badge.setText(f"{source.fps:.1f} FPS" if source.fps > 0 else "FPS N/A")

        duration = source.times[-1] if source.times else 0.0
        self.summary_label.setText(
            f"{source.display_name}  ·  共 {len(source)} 帧  ·  时长 {format_timecode(duration)}"
        )

        if source.skipped_frames > 0:
            self.warning_badge.setText(f"⚠ RAW 尾部截断：已跳过 {source.skipped_frames} 个不完整帧")
            self.warning_badge.setVisible(True)
        else:
            self.warning_badge.setVisible(False)
