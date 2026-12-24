"""Runtime Material Design 3 ThemeManager (live Light/Dark toggle & palette switching)."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from .color_scheme import BLUE_MIKU_THEME, THEME_PACKS, ColorScheme, ThemePack


def build_md3_stylesheet(c: ColorScheme) -> str:
    """Generate clean Material Design 3 QSS for standard Qt controls."""
    return f"""
QMainWindow, QDialog {{
    background-color: {c.background};
    color: {c.on_background};
}}
QWidget {{
    color: {c.on_surface};
    font-size: 13px;
}}
QSplitter::handle {{
    background-color: {c.outline_variant};
    border-radius: 2px;
    margin: 2px;
}}
QSplitter::handle:hover {{
    background-color: {c.primary};
}}
QScrollArea {{
    background-color: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {c.outline_variant};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c.outline};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background: {c.outline_variant};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {c.outline};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}
QTreeWidget, QListWidget, QTableWidget {{
    background-color: {c.surface_container_lowest};
    color: {c.on_surface};
    border: 1px solid {c.outline_variant};
    border-radius: 12px;
    padding: 4px;
    outline: none;
}}
QTreeWidget::branch, QTreeWidget::branch:selected, QTreeWidget::branch:hover {{
    background-color: transparent;
}}
QTreeWidget::item, QListWidget::item {{
    padding: 5px 8px;
    border-radius: 8px;
    margin: 1px 2px;
}}
QTreeWidget::item:hover, QListWidget::item:hover {{
    background-color: {c.surface_container_high};
}}
QTreeWidget::item:selected, QListWidget::item:selected {{
    background-color: {c.secondary_container};
    color: {c.on_secondary_container};
    font-weight: 600;
}}
QHeaderView::section {{
    background-color: {c.surface_container};
    color: {c.on_surface_variant};
    border: none;
    border-bottom: 1px solid {c.outline_variant};
    padding: 6px 8px;
    font-weight: 600;
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {c.surface_container_high};
    color: {c.on_surface};
    border: 1px solid {c.outline_variant};
    border-radius: 10px;
    padding: 5px 10px;
    min-height: 22px;
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
    border-color: {c.outline};
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border: 1.5px solid {c.primary};
    background-color: {c.surface_container_highest};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background-color: transparent;
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background-color: {c.surface_container_high};
    color: {c.on_surface};
    border: 1px solid {c.outline_variant};
    border-radius: 10px;
    padding: 4px;
    selection-background-color: {c.secondary_container};
    selection-color: {c.on_secondary_container};
    outline: none;
}}
QProgressBar {{
    background-color: {c.surface_container_highest};
    border: none;
    border-radius: 6px;
    height: 10px;
    text-align: center;
    color: {c.on_surface};
    font-size: 11px;
}}
QProgressBar::chunk {{
    background-color: {c.primary};
    border-radius: 6px;
}}
QTextEdit, QPlainTextEdit {{
    background-color: {c.surface_container_lowest};
    color: {c.on_surface};
    border: 1px solid {c.outline_variant};
    border-radius: 12px;
    padding: 8px;
}}
QToolTip {{
    background-color: {c.surface_container_highest};
    color: {c.on_surface};
    border: 1px solid {c.outline_variant};
    border-radius: 8px;
    padding: 5px 8px;
}}
QStatusBar {{
    background-color: {c.surface_container_low};
    color: {c.on_surface_variant};
    border-top: 1px solid {c.outline_variant};
}}
QCheckBox {{
    spacing: 8px;
    color: {c.on_surface};
}}
"""


class ThemeManager(QObject):
    """Centralized MD3 theme controller propagating live updates to all widgets."""

    theme_changed = Signal(object)  # emits ColorScheme

    def __init__(
        self,
        pack_id: str = BLUE_MIKU_THEME.pack_id,
        *,
        dark_mode: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack_id = pack_id if pack_id in THEME_PACKS else BLUE_MIKU_THEME.pack_id
        self._dark_mode = bool(dark_mode)

    @property
    def pack_id(self) -> str:
        return self._pack_id

    @property
    def dark_mode(self) -> bool:
        return self._dark_mode

    @property
    def pack(self) -> ThemePack:
        return THEME_PACKS.get(self._pack_id, BLUE_MIKU_THEME)

    @property
    def scheme(self) -> ColorScheme:
        return self.pack.dark if self._dark_mode else self.pack.light

    def apply_to_app(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setStyleSheet(build_md3_stylesheet(self.scheme))
        self.theme_changed.emit(self.scheme)

    def set_pack(self, pack_id: str) -> None:
        if pack_id not in THEME_PACKS:
            return
        if pack_id == self._pack_id:
            return
        self._pack_id = pack_id
        self.apply_to_app()

    def set_dark_mode(self, dark_mode: bool) -> None:
        flag = bool(dark_mode)
        if flag == self._dark_mode:
            return
        self._dark_mode = flag
        self.apply_to_app()

    def toggle_dark_mode(self) -> bool:
        self.set_dark_mode(not self._dark_mode)
        return self._dark_mode
