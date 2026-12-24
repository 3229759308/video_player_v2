"""Creeper-Qt inspired Material Design 3 widgets (Card, Button, Slider, Switch, Badge)."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..theme.color_scheme import ColorScheme
from ..theme.theme_manager import ThemeManager


def _blend(base: QColor, overlay: QColor, alpha: float) -> QColor:
    a = min(max(alpha, 0.0), 1.0)
    return QColor(
        round(base.red() * (1.0 - a) + overlay.red() * a),
        round(base.green() * (1.0 - a) + overlay.green() * a),
        round(base.blue() * (1.0 - a) + overlay.blue() * a),
        base.alpha(),
    )


class Md3Card(QFrame):
    """Material Design 3 tonal card container replacing legacy QGroupBox."""

    def __init__(
        self,
        theme: ThemeManager,
        *,
        title: str = "",
        subtitle: str = "",
        outlined: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._outlined = outlined
        self._scheme = theme.scheme

        self.setObjectName("Md3Card")
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(14, 12, 14, 12)
        self._root_layout.setSpacing(8)

        self._title_label: QLabel | None = None
        self._subtitle_label: QLabel | None = None
        self._header_row: QHBoxLayout | None = None
        if title:
            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 2)
            header.setSpacing(8)
            self._title_label = QLabel(title, self)
            header.addWidget(self._title_label)
            header.addStretch(1)
            if subtitle:
                self._subtitle_label = QLabel(subtitle, self)
                header.addWidget(self._subtitle_label)
            self._header_row = header
            self._root_layout.addLayout(header)

        self._body_layout = QVBoxLayout()
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(8)
        self._root_layout.addLayout(self._body_layout)

        theme.theme_changed.connect(self._on_theme_changed)
        self._apply_palette(theme.scheme)

    @property
    def body_layout(self) -> QVBoxLayout:
        return self._body_layout

    @property
    def header_row(self) -> QHBoxLayout | None:
        return self._header_row

    def set_subtitle(self, text: str) -> None:
        if self._subtitle_label is not None:
            self._subtitle_label.setText(text)

    def _on_theme_changed(self, scheme: ColorScheme) -> None:
        self._scheme = scheme
        self._apply_palette(scheme)

    def _apply_palette(self, c: ColorScheme) -> None:
        bg = c.surface_container_low if not self._outlined else c.surface
        border = f"1px solid {c.outline_variant}"
        self.setStyleSheet(
            f"QFrame#Md3Card {{ background-color: {bg}; border: {border}; border-radius: 14px; }}"
        )
        if self._title_label is not None:
            self._title_label.setStyleSheet(
                f"color: {c.on_surface}; font-size: 13px; font-weight: 700; "
                "background: transparent; border: none;"
            )
        if self._subtitle_label is not None:
            self._subtitle_label.setStyleSheet(
                f"color: {c.on_surface_variant}; font-size: 11px; "
                "background: transparent; border: none;"
            )


class Md3Button(QPushButton):
    """Pill-rounded MD3 button with smooth hover/press state layer animation."""

    def __init__(
        self,
        text: str,
        theme: ThemeManager,
        *,
        variant: str = "tonal",  # filled | tonal | outlined | text | danger
        compact: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._theme = theme
        self._variant = variant
        self._scheme = theme.scheme
        self._compact = compact
        self._hover_ratio = 0.0
        self._pressed = False

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(28 if compact else 34)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(130)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)

        theme.theme_changed.connect(self._on_theme_changed)

    def set_variant(self, variant: str) -> None:
        if self._variant != variant:
            self._variant = variant
            self.update()

    def _on_theme_changed(self, scheme: ColorScheme) -> None:
        self._scheme = scheme
        self.update()

    def _on_anim_value(self, value: object) -> None:
        if isinstance(value, float | int):
            self._hover_ratio = float(value)
            self.update()

    def _animate_to(self, target: float) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._hover_ratio)
        self._anim.setEndValue(target)
        self._anim.start()

    def enterEvent(self, event: QEvent) -> None:
        super().enterEvent(event)
        if self.isEnabled():
            self._animate_to(1.0)

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._pressed = False
        self._animate_to(0.0)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        pad_x = 22 if self._compact else 30
        w = fm.horizontalAdvance(self.text()) + pad_x
        h = 28 if self._compact else 34
        return QSize(max(w, 56 if self._compact else 68), h)

    def _colors(self) -> tuple[QColor, QColor, QColor | None]:
        c = self._scheme
        if self._variant == "filled":
            return QColor(c.primary), QColor(c.on_primary), None
        if self._variant == "danger":
            return QColor(c.error_container), QColor(c.on_error_container), None
        if self._variant == "outlined":
            return QColor(0, 0, 0, 0), QColor(c.primary), QColor(c.outline)
        if self._variant == "text":
            return QColor(0, 0, 0, 0), QColor(c.primary), None
        return QColor(c.secondary_container), QColor(c.on_secondary_container), None

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        radius = min(rect.height() / 2.0, 14.0)
        bg, fg, border = self._colors()

        if not self.isEnabled():
            c = self._scheme
            bg = QColor(c.surface_container_high)
            bg.setAlpha(150)
            fg = QColor(c.on_surface_variant)
            fg.setAlpha(110)
            border = QColor(c.outline_variant) if border is not None else None
        else:
            layer_alpha = 0.14 if self._pressed else 0.08 * self._hover_ratio
            if layer_alpha > 0.0:
                if bg.alpha() == 0:
                    bg = QColor(fg)
                    bg.setAlphaF(layer_alpha)
                else:
                    bg = _blend(bg, fg, layer_alpha)

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        if bg.alpha() > 0:
            painter.fillPath(path, bg)
        if border is not None:
            painter.setPen(QPen(border, 1.2))
            painter.drawPath(path)

        font = painter.font()
        font.setWeight(font.Weight.DemiBold)
        font.setPixelSize(12 if self._compact else 13)
        painter.setFont(font)
        painter.setPen(fg)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())


class Md3Slider(QWidget):
    """Creeper-Qt MD3 pill-track slider with rounded vertical handle and direct seek."""

    value_changed = Signal(int)
    slider_pressed = Signal()
    slider_released = Signal()

    def __init__(
        self,
        theme: ThemeManager,
        *,
        minimum: int = 0,
        maximum: int = 100,
        value: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._scheme = theme.scheme
        self._min = int(minimum)
        self._max = max(self._min, int(maximum))
        self._value = min(max(int(value), self._min), self._max)
        self._dragging = False
        self._hovered = False

        self.setMinimumHeight(28)
        self.setMinimumWidth(80)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        theme.theme_changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, scheme: ColorScheme) -> None:
        self._scheme = scheme
        self.update()

    def minimum(self) -> int:
        return self._min

    def maximum(self) -> int:
        return self._max

    def value(self) -> int:
        return self._value

    def setRange(self, minimum: int, maximum: int) -> None:
        self._min = int(minimum)
        self._max = max(self._min, int(maximum))
        clamped = min(max(self._value, self._min), self._max)
        if clamped != self._value:
            self._value = clamped
            self.value_changed.emit(self._value)
        self.update()

    def setValue(self, value: int) -> None:
        clamped = min(max(int(value), self._min), self._max)
        if clamped == self._value:
            return
        self._value = clamped
        self.update()
        self.value_changed.emit(self._value)

    def _x_to_value(self, x: float) -> int:
        margin = 10.0
        span = max(1.0, self.width() - 2.0 * margin)
        ratio = min(max((x - margin) / span, 0.0), 1.0)
        if self._max == self._min:
            return self._min
        return round(self._min + ratio * (self._max - self._min))

    def enterEvent(self, event: QEvent) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._dragging = True
            self.slider_pressed.emit()
            self.setValue(self._x_to_value(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self.isEnabled():
            self.setValue(self._x_to_value(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.slider_released.emit()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = self._scheme

        margin = 10.0
        w = max(1.0, self.width() - 2.0 * margin)
        cy = self.height() / 2.0
        ratio = (
            (self._value - self._min) / float(self._max - self._min)
            if self._max > self._min
            else 0.0
        )
        handle_x = margin + ratio * w
        track_h = 8.0
        gap = 6.0

        active_color = QColor(c.primary) if self.isEnabled() else QColor(c.outline)
        inactive_color = QColor(c.surface_container_highest)

        # Active left track
        left_end = handle_x - gap
        if left_end > margin:
            active_rect = QRectF(margin, cy - track_h / 2.0, left_end - margin, track_h)
            painter.setBrush(active_color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(active_rect, track_h / 2.0, track_h / 2.0)

        # Inactive right track
        right_start = handle_x + gap
        right_end = margin + w
        if right_end > right_start:
            inactive_rect = QRectF(
                right_start, cy - track_h / 2.0, right_end - right_start, track_h
            )
            painter.setBrush(inactive_color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(inactive_rect, track_h / 2.0, track_h / 2.0)

        # MD3 vertical pill handle
        handle_w = 5.0 if self._dragging else 4.0
        handle_h = 22.0 if (self._hovered or self._dragging) else 19.0
        handle_rect = QRectF(
            handle_x - handle_w / 2.0,
            cy - handle_h / 2.0,
            handle_w,
            handle_h,
        )
        painter.setBrush(active_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(handle_rect, handle_w / 2.0, handle_w / 2.0)


class Md3Switch(QAbstractButton):
    """Animated Creeper-Qt Material Design 3 pill toggle switch."""

    def __init__(
        self,
        theme: ThemeManager,
        *,
        checked: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._scheme = theme.scheme
        self.setCheckable(True)
        self.setChecked(checked)
        self._progress = 1.0 if checked else 0.0
        self.setFixedSize(46, 26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)

        self.toggled.connect(self._on_toggled)
        theme.theme_changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, scheme: ColorScheme) -> None:
        self._scheme = scheme
        self.update()

    def _on_anim_value(self, value: object) -> None:
        if isinstance(value, float | int):
            self._progress = float(value)
            self.update()

    def _on_toggled(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = self._scheme

        track_rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        radius = track_rect.height() / 2.0

        off_track = QColor(c.surface_container_highest)
        on_track = QColor(c.primary)
        track_color = _blend(off_track, on_track, self._progress)

        painter.setBrush(track_color)
        if self._progress < 0.5:
            painter.setPen(QPen(QColor(c.outline), 1.4))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(track_rect, radius, radius)

        thumb_d = 14.0 + 4.0 * self._progress
        left_cx = 13.0
        right_cx = self.width() - 13.0
        cx = left_cx + (right_cx - left_cx) * self._progress
        cy = self.height() / 2.0
        thumb_color = _blend(QColor(c.outline), QColor(c.on_primary), self._progress)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(thumb_color)
        painter.drawEllipse(QRectF(cx - thumb_d / 2.0, cy - thumb_d / 2.0, thumb_d, thumb_d))


class Md3Badge(QLabel):
    """Compact MD3 tonal status chip/badge."""

    def __init__(
        self,
        text: str,
        theme: ThemeManager,
        *,
        variant: str = "secondary",  # primary | secondary | tertiary | error | neutral
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._theme = theme
        self._variant = variant
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        theme.theme_changed.connect(self._apply)
        self._apply(theme.scheme)

    def set_variant(self, variant: str) -> None:
        if self._variant != variant:
            self._variant = variant
            self._apply(self._theme.scheme)

    def _apply(self, c: ColorScheme) -> None:
        mapping = {
            "primary": (c.primary_container, c.on_primary_container),
            "secondary": (c.secondary_container, c.on_secondary_container),
            "tertiary": (c.tertiary_container, c.on_tertiary_container),
            "error": (c.error_container, c.on_error_container),
            "neutral": (c.surface_container_high, c.on_surface_variant),
        }
        bg, fg = mapping.get(self._variant, (c.secondary_container, c.on_secondary_container))
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 9px; "
            "padding: 2px 9px; font-size: 11px; font-weight: 600;"
        )
