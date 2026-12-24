"""MD3 frame extraction card (single frame J, interval batch K, v2 label bridge, multi-video)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSpinBox,
    QWidget,
)

from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Button, Md3Card

PRESET_INTERVALS: tuple[int, ...] = (5, 10, 15, 30, 60)


class ExtractionPanel(Md3Card):
    """Controls for single-frame save [J], interval batch extraction [K], and v2 dataset export."""

    save_single_clicked = Signal()
    toggle_batch_clicked = Signal()
    pick_single_dir_clicked = Signal()
    pick_batch_dir_clicked = Signal()
    open_multi_batch_clicked = Signal()
    export_label_v2_clicked = Signal()

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(theme, title="抽帧与数据导出", parent=parent)

        # Single-frame action + directory
        single_row = QHBoxLayout()
        single_row.setSpacing(6)
        self.single_btn = Md3Button("保存当前帧 [J]", theme, variant="tonal", parent=self)
        self.single_btn.clicked.connect(self.save_single_clicked.emit)
        single_row.addWidget(self.single_btn, 1)

        self.single_dir_btn = Md3Button(
            "单帧目录", theme, variant="outlined", compact=True, parent=self
        )
        self.single_dir_btn.clicked.connect(self.pick_single_dir_clicked.emit)
        single_row.addWidget(self.single_dir_btn)
        self.body_layout.addLayout(single_row)

        self.single_dir_label = QLabel("单帧输出：未设置", self)
        self.single_dir_label.setWordWrap(True)
        self.body_layout.addWidget(self.single_dir_label)

        # Interval selector
        interval_row = QHBoxLayout()
        interval_row.setSpacing(6)
        interval_row.addWidget(QLabel("批量间隔", self))
        self.interval_combo = QComboBox(self)
        for val in PRESET_INTERVALS:
            self.interval_combo.addItem(f"每 {val} 帧", val)
        self.interval_combo.addItem("自定义", 0)
        self.interval_combo.setCurrentIndex(1)  # default 10
        self.interval_combo.currentIndexChanged.connect(self._on_interval_mode_changed)
        interval_row.addWidget(self.interval_combo, 1)

        self.custom_interval_spin = QSpinBox(self)
        self.custom_interval_spin.setRange(1, 10000)
        self.custom_interval_spin.setValue(10)
        self.custom_interval_spin.setVisible(False)
        self.custom_interval_spin.setMinimumWidth(72)
        interval_row.addWidget(self.custom_interval_spin)
        self.body_layout.addLayout(interval_row)

        # Batch action + directory
        batch_row = QHBoxLayout()
        batch_row.setSpacing(6)
        self.batch_btn = Md3Button("间隔批量抽帧 [K]", theme, variant="tonal", parent=self)
        self.batch_btn.clicked.connect(self.toggle_batch_clicked.emit)
        batch_row.addWidget(self.batch_btn, 1)

        self.batch_dir_btn = Md3Button(
            "批量目录", theme, variant="outlined", compact=True, parent=self
        )
        self.batch_dir_btn.clicked.connect(self.pick_batch_dir_clicked.emit)
        batch_row.addWidget(self.batch_dir_btn)
        self.body_layout.addLayout(batch_row)

        self.batch_dir_label = QLabel("批量输出：未设置", self)
        self.batch_dir_label.setWordWrap(True)
        self.body_layout.addWidget(self.batch_dir_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.body_layout.addWidget(self.progress_bar)

        # Ecosystem bridges
        bridge_row = QHBoxLayout()
        bridge_row.setSpacing(6)
        self.export_v2_btn = Md3Button(
            "导出标注样本 (v2)", theme, variant="outlined", compact=True, parent=self
        )
        self.export_v2_btn.setToolTip(
            "将当前帧原始图像 + 模型预测结果导出为 label_tool_v2 可直接打开的 schema v2 JSON"
        )
        self.export_v2_btn.clicked.connect(self.export_label_v2_clicked.emit)
        bridge_row.addWidget(self.export_v2_btn, 1)

        self.multi_batch_btn = Md3Button(
            "多视频批抽...", theme, variant="text", compact=True, parent=self
        )
        self.multi_batch_btn.clicked.connect(self.open_multi_batch_clicked.emit)
        bridge_row.addWidget(self.multi_batch_btn)
        self.body_layout.addLayout(bridge_row)

    def _on_interval_mode_changed(self) -> None:
        val = self.interval_combo.currentData()
        self.custom_interval_spin.setVisible(val == 0)

    def current_interval(self) -> int:
        val = self.interval_combo.currentData()
        if isinstance(val, int) and val > 0:
            return val
        return int(self.custom_interval_spin.value())

    def set_interval(self, interval: int) -> None:
        val = max(1, int(interval))
        if val in PRESET_INTERVALS:
            self.interval_combo.setCurrentIndex(PRESET_INTERVALS.index(val))
            self.custom_interval_spin.setVisible(False)
        else:
            self.interval_combo.setCurrentIndex(len(PRESET_INTERVALS))
            self.custom_interval_spin.setValue(val)
            self.custom_interval_spin.setVisible(True)

    def set_single_dir(self, path: Path) -> None:
        self.single_dir_label.setText(f"单帧输出：{path}")
        self.single_dir_label.setToolTip(str(path))

    def set_batch_dir(self, path: Path) -> None:
        self.batch_dir_label.setText(f"批量输出：{path}")
        self.batch_dir_label.setToolTip(str(path))

    def set_running(self, running: bool) -> None:
        if running:
            self.batch_btn.setText("停止批量抽帧 [K]")
            self.batch_btn.set_variant("danger")
            self.progress_bar.setVisible(True)
        else:
            self.batch_btn.setText("间隔批量抽帧 [K]")
            self.batch_btn.set_variant("tonal")

    def set_progress(self, done: int, total: int) -> None:
        self.progress_bar.setVisible(total > 0)
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(min(done, max(1, total)))
        self.progress_bar.setFormat(f"{done} / {total}")
