"""MD3 hot-pluggable model & inference panel (A/B compare [/], Ctrl+R reload, MD3 switch [E])."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QWidget,
)

from ...domain.models import ModelCatalogEntry
from ...domain.plugin_api import DetectorPlugin
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Badge, Md3Button, Md3Card, Md3Switch


class PluginInferencePanel(Md3Card):
    """Hot-pluggable detector selection, reload, thresholds, A/B switch, and clip inference card."""

    model_changed = Signal(object)  # Path | None
    refresh_models_clicked = Signal()
    browse_model_clicked = Signal()
    prev_model_clicked = Signal()
    next_model_clicked = Signal()
    plugin_changed = Signal(str)  # "auto" or plugin_id
    backend_changed = Signal(str)  # "auto" | "openvino" | "onnxruntime"
    reload_plugins_clicked = Signal()
    open_plugin_manager_clicked = Signal()
    thresholds_changed = Signal(float, float)  # conf, iou
    overlay_toggled = Signal(bool)
    toggle_inference_clicked = Signal()

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(theme, title="热插拔模型识别", subtitle="插件已就绪", parent=parent)
        self._suppress = False
        self._models: list[Path] = []

        # Model row + A/B quick switches + browse
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self.model_combo = QComboBox(self)
        self.model_combo.setMinimumWidth(110)
        self.model_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_combo.setMinimumContentsLength(10)
        self.model_combo.currentIndexChanged.connect(self._on_model_idx_changed)
        model_row.addWidget(self.model_combo, 1)

        self.prev_model_btn = Md3Button("[", theme, variant="outlined", compact=True, parent=self)
        self.prev_model_btn.setFixedWidth(30)
        self.prev_model_btn.setToolTip("切换到上一个模型对比 [[]")
        self.prev_model_btn.clicked.connect(self.prev_model_clicked.emit)
        model_row.addWidget(self.prev_model_btn)

        self.next_model_btn = Md3Button("]", theme, variant="outlined", compact=True, parent=self)
        self.next_model_btn.setFixedWidth(30)
        self.next_model_btn.setToolTip("切换到下一个模型对比 []]")
        self.next_model_btn.clicked.connect(self.next_model_clicked.emit)
        model_row.addWidget(self.next_model_btn)

        self.refresh_models_btn = Md3Button(
            "↻", theme, variant="outlined", compact=True, parent=self
        )
        self.refresh_models_btn.setFixedWidth(30)
        self.refresh_models_btn.setToolTip("重新扫描模型目录（放入或替换 Release 模型后点击刷新）")
        self.refresh_models_btn.clicked.connect(self.refresh_models_clicked.emit)
        model_row.addWidget(self.refresh_models_btn)

        self.browse_model_btn = Md3Button("浏览", theme, variant="tonal", compact=True, parent=self)
        self.browse_model_btn.clicked.connect(self.browse_model_clicked.emit)
        model_row.addWidget(self.browse_model_btn)
        self.body_layout.addLayout(model_row)

        # Plugin selector + Hot-Reload + Manager
        plugin_row = QHBoxLayout()
        plugin_row.setSpacing(6)
        self.plugin_combo = QComboBox(self)
        self.plugin_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.plugin_combo.setMinimumContentsLength(10)
        self.plugin_combo.currentIndexChanged.connect(self._on_plugin_idx_changed)
        plugin_row.addWidget(self.plugin_combo, 1)

        self.reload_btn = Md3Button("重载", theme, variant="outlined", compact=True, parent=self)
        self.reload_btn.setToolTip("热重载所有外挂插件并清空旧插件缓存 [Ctrl+R]")
        self.reload_btn.clicked.connect(self.reload_plugins_clicked.emit)
        plugin_row.addWidget(self.reload_btn)

        self.manager_btn = Md3Button("管理", theme, variant="text", compact=True, parent=self)
        self.manager_btn.clicked.connect(self.open_plugin_manager_clicked.emit)
        plugin_row.addWidget(self.manager_btn)
        self.body_layout.addLayout(plugin_row)

        # Backend row
        backend_row = QHBoxLayout()
        backend_row.setSpacing(6)
        backend_row.addWidget(QLabel("推理后端", self))
        self.backend_combo = QComboBox(self)
        self.backend_combo.addItem("自动后端 (auto)", "auto")
        self.backend_combo.addItem("OpenVINO CPU (.xml/.onnx)", "openvino")
        self.backend_combo.addItem("ONNX Runtime (CPU / GPU)", "onnxruntime")
        self.backend_combo.currentIndexChanged.connect(self._on_backend_idx_changed)
        backend_row.addWidget(self.backend_combo, 1)
        self.body_layout.addLayout(backend_row)

        # Thresholds row
        thresh_row = QHBoxLayout()
        thresh_row.setSpacing(6)
        thresh_row.addWidget(QLabel("Conf", self))
        self.conf_spin = QDoubleSpinBox(self)
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.25)
        self.conf_spin.valueChanged.connect(self._on_threshold_changed)
        thresh_row.addWidget(self.conf_spin, 1)

        thresh_row.addWidget(QLabel("IoU", self))
        self.iou_spin = QDoubleSpinBox(self)
        self.iou_spin.setRange(0.05, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(0.45)
        self.iou_spin.valueChanged.connect(self._on_threshold_changed)
        thresh_row.addWidget(self.iou_spin, 1)
        self.body_layout.addLayout(thresh_row)

        # Status badges row
        stats_row = QHBoxLayout()
        stats_row.setSpacing(6)
        self.backend_badge = Md3Badge("未加载模型", theme, variant="neutral", parent=self)
        self.latency_badge = Md3Badge("-- ms", theme, variant="tertiary", parent=self)
        stats_row.addWidget(self.backend_badge)
        stats_row.addWidget(self.latency_badge)
        stats_row.addStretch(1)
        self.body_layout.addLayout(stats_row)

        # Overlay MD3 switch row
        overlay_row = QHBoxLayout()
        overlay_row.setSpacing(8)
        overlay_label = QLabel("显示识别叠加框 [E]", self)
        overlay_row.addWidget(overlay_label)
        overlay_row.addStretch(1)
        self.overlay_switch = Md3Switch(theme, checked=True, parent=self)
        self.overlay_switch.toggled.connect(self.overlay_toggled.emit)
        overlay_row.addWidget(self.overlay_switch)
        self.body_layout.addLayout(overlay_row)

        # Run/Stop/Resume inference button + progress
        self.infer_btn = Md3Button("开始整段识别 [F]", theme, variant="filled", parent=self)
        self.infer_btn.clicked.connect(self.toggle_inference_clicked.emit)
        self.body_layout.addWidget(self.infer_btn)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.body_layout.addWidget(self.progress_bar)

    def set_models(
        self,
        models: Sequence[ModelCatalogEntry | Path],
        current: Path | None = None,
    ) -> None:
        self._suppress = True
        try:
            entries = [
                item
                if isinstance(item, ModelCatalogEntry)
                else ModelCatalogEntry(path=item, display_name=item.name, tooltip=str(item))
                for item in models
            ]
            self._models = [entry.path for entry in entries]
            self.model_combo.clear()
            if not entries:
                self.model_combo.addItem("（拖入或点击浏览选择模型）", None)
                self.model_combo.setToolTip("")
            else:
                for entry in entries:
                    self.model_combo.addItem(entry.display_name, entry.path)
                    self.model_combo.setItemData(
                        self.model_combo.count() - 1,
                        entry.tooltip or str(entry.path),
                        Qt.ItemDataRole.ToolTipRole,
                    )
                if current is not None:
                    for i, entry in enumerate(entries):
                        if entry.path == current:
                            self.model_combo.setCurrentIndex(i)
                            break
                self._sync_model_tooltip()
        finally:
            self._suppress = False

    def _sync_model_tooltip(self) -> None:
        idx = self.model_combo.currentIndex()
        tip = self.model_combo.itemData(idx, Qt.ItemDataRole.ToolTipRole) if idx >= 0 else ""
        self.model_combo.setToolTip(str(tip) if tip else "")

    def current_model_label(self) -> str:
        return self.model_combo.currentText()

    def current_model(self) -> Path | None:
        data = self.model_combo.currentData()
        return data if isinstance(data, Path) else None

    def step_model(self, delta: int) -> Path | None:
        if len(self._models) < 2:
            return None
        idx = self.model_combo.currentIndex()
        if idx < 0:
            idx = 0
        nxt = (idx + delta) % len(self._models)
        self.model_combo.setCurrentIndex(nxt)
        return self._models[nxt]

    def set_plugins(
        self,
        plugins: Sequence[DetectorPlugin],
        *,
        selected_id: str = "auto",
        failed_count: int = 0,
    ) -> None:
        self._suppress = True
        try:
            self.plugin_combo.clear()
            self.plugin_combo.addItem("自动识别插件 (auto)", "auto")
            target_idx = 0
            for plugin in plugins:
                m = plugin.manifest
                self.plugin_combo.addItem(f"{m.display_name}", m.plugin_id)
                if m.plugin_id == selected_id:
                    target_idx = self.plugin_combo.count() - 1
            self.plugin_combo.setCurrentIndex(target_idx)
            suffix = f" · {failed_count} 失败" if failed_count > 0 else ""
            self.set_subtitle(f"{len(plugins)} 插件{suffix}")
        finally:
            self._suppress = False

    def current_plugin_id(self) -> str:
        data = self.plugin_combo.currentData()
        return str(data) if data else "auto"

    def current_backend_preference(self) -> str:
        data = self.backend_combo.currentData()
        return str(data) if data else "auto"

    def set_cuda_available(self, available: bool) -> None:
        self._suppress = True
        try:
            for i in range(self.backend_combo.count()):
                val = self.backend_combo.itemData(i)
                if val == "auto":
                    self.backend_combo.setItemText(
                        i,
                        "自动后端 (CUDA GPU 优先)" if available else "自动后端 (auto)",
                    )
                elif val == "onnxruntime":
                    self.backend_combo.setItemText(
                        i,
                        "ONNX Runtime (CUDA GPU)" if available else "ONNX Runtime (CPU / GPU)",
                    )
        finally:
            self._suppress = False

    def set_backend_preference(self, pref: str) -> None:
        self._suppress = True
        try:
            for i in range(self.backend_combo.count()):
                if self.backend_combo.itemData(i) == pref:
                    self.backend_combo.setCurrentIndex(i)
                    break
        finally:
            self._suppress = False

    def set_thresholds(self, conf: float, iou: float) -> None:
        self._suppress = True
        try:
            self.conf_spin.setValue(conf)
            self.iou_spin.setValue(iou)
        finally:
            self._suppress = False

    def set_runtime_status(self, backend_text: str, latency_text: str, *, active: bool) -> None:
        self.backend_badge.setText(backend_text)
        self.backend_badge.set_variant("primary" if active else "neutral")
        self.latency_badge.setText(latency_text)

    def set_inference_state(
        self,
        *,
        running: bool,
        completed: int,
        total: int,
    ) -> None:
        if running:
            self.infer_btn.setText("停止识别 [F]")
            self.infer_btn.set_variant("danger")
            self.progress_bar.setVisible(True)
        elif total > 0 and completed >= total:
            self.infer_btn.setText("重新识别 [F]")
            self.infer_btn.set_variant("tonal")
            self.progress_bar.setVisible(True)
        elif completed > 0:
            self.infer_btn.setText("继续识别 [F]")
            self.infer_btn.set_variant("filled")
            self.progress_bar.setVisible(True)
        else:
            self.infer_btn.setText("开始整段识别 [F]")
            self.infer_btn.set_variant("filled")
            self.progress_bar.setVisible(False)

        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(completed, total))
            self.progress_bar.setFormat(f"{completed} / {total}")

    def _on_model_idx_changed(self) -> None:
        self._sync_model_tooltip()
        if not self._suppress:
            self.model_changed.emit(self.current_model())

    def _on_plugin_idx_changed(self) -> None:
        if not self._suppress:
            self.plugin_changed.emit(self.current_plugin_id())

    def _on_backend_idx_changed(self) -> None:
        if not self._suppress:
            self.backend_changed.emit(self.current_backend_preference())

    def _on_threshold_changed(self) -> None:
        if not self._suppress:
            self.thresholds_changed.emit(self.conf_spin.value(), self.iou_spin.value())
