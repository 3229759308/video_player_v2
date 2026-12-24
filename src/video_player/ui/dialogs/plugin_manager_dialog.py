"""Hot-pluggable plugin manager & diagnostics dialog (error isolation viewer + live reload)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...application.plugin_manager import PluginManager
from ...domain.plugin_api import PluginLoadRecord
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Button, Md3Card


class PluginManagerDialog(QDialog):
    """Displays loaded & failed detector plugins, manages plugin/model dirs, and triggers reload."""

    plugins_reloaded = Signal()
    plugin_dir_added = Signal(object)  # Path
    model_dir_added = Signal(object)  # Path

    def __init__(
        self,
        theme: ThemeManager,
        plugin_manager: PluginManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._pm = plugin_manager
        self._records: list[PluginLoadRecord] = []

        self.setWindowTitle("热插拔模型插件管理")
        self.resize(780, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        dirs_card = Md3Card(theme, title="插件扫描目录", parent=self)
        self.dirs_label = QLabel(self)
        self.dirs_label.setWordWrap(True)
        dirs_card.body_layout.addWidget(self.dirs_label)

        dir_btns = QHBoxLayout()
        add_plugin_dir_btn = Md3Button(
            "添加插件目录", theme, variant="tonal", compact=True, parent=self
        )
        add_plugin_dir_btn.clicked.connect(self._on_add_plugin_dir)
        dir_btns.addWidget(add_plugin_dir_btn)

        add_model_dir_btn = Md3Button(
            "添加模型扫描目录", theme, variant="outlined", compact=True, parent=self
        )
        add_model_dir_btn.clicked.connect(self._on_add_model_dir)
        dir_btns.addWidget(add_model_dir_btn)

        dir_btns.addStretch(1)

        reload_btn = Md3Button(
            "立即热重载 [Ctrl+R]", theme, variant="filled", compact=True, parent=self
        )
        reload_btn.clicked.connect(self._on_reload)
        dir_btns.addWidget(reload_btn)
        dirs_card.body_layout.addLayout(dir_btns)
        root.addWidget(dirs_card)

        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(
            ["状态", "插件 ID", "名称", "版本", "支持后缀", "来源"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(self._on_row_selected)
        root.addWidget(self.table, 1)

        self.detail_box = QPlainTextEdit(self)
        self.detail_box.setReadOnly(True)
        self.detail_box.setMaximumHeight(120)
        self.detail_box.setPlaceholderText("选择一行查看插件说明或隔离的报错堆栈...")
        root.addWidget(self.detail_box)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = Md3Button("关闭", theme, variant="outlined", parent=self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

        self.refresh_view()

    def refresh_view(self) -> None:
        self._records = self._pm.list_records()
        dirs_text = "\n".join(f"• {p}" for p in self._pm.plugin_dirs) or "（无扫描目录）"
        self.dirs_label.setText(dirs_text)

        self.table.setRowCount(len(self._records))
        for row, rec in enumerate(self._records):
            status = "✅ 已加载" if rec.loaded else "❌ 已隔离"
            exts = ", ".join(rec.extensions) if rec.extensions else "-"
            values = (
                status,
                rec.plugin_id,
                rec.display_name,
                rec.version or "-",
                exts,
                rec.source,
            )
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))
        if self._records:
            self.table.selectRow(0)
            self._show_record_detail(self._records[0])

    def _on_row_selected(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if 0 <= row < len(self._records):
            self._show_record_detail(self._records[row])

    def _show_record_detail(self, rec: PluginLoadRecord) -> None:
        if rec.loaded:
            self.detail_box.setPlainText(
                f"[{rec.plugin_id}] {rec.display_name} v{rec.version}\n"
                f"来源：{rec.source}\n"
                f"说明：{rec.description or '（无描述）'}"
            )
        else:
            self.detail_box.setPlainText(
                f"插件加载失败并已安全隔离（不影响其他插件）\n来源：{rec.source}\n\n{rec.error}"
            )

    def _on_reload(self) -> None:
        self._pm.reload_plugins()
        self.refresh_view()
        self.plugins_reloaded.emit()

    def _on_add_plugin_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "添加外挂插件扫描目录")
        if chosen:
            path = Path(chosen)
            self.plugin_dir_added.emit(path)
            self.refresh_view()

    def _on_add_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "添加模型权重扫描目录")
        if chosen:
            self.model_dir_added.emit(Path(chosen))
