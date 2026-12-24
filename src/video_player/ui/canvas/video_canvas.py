"""Interactive video viewport widget with zoom/pan, exposure preview, overlays, and drag-and-drop."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from ...domain.models import FramePrediction
from ..theme.color_scheme import ColorScheme
from ..theme.theme_manager import ThemeManager
from .exposure import apply_exposure_preview
from .overlay_renderer import draw_prediction_overlay
from .viewport import ViewportState


class VideoCanvas(QWidget):
    """Displays video frames with preview-only exposure, zoom/pan, and model overlay rendering."""

    zoom_changed = Signal(float)
    model_dropped = Signal(object)  # Path
    media_dropped = Signal(object)  # Path

    def __init__(
        self,
        theme: ThemeManager,
        *,
        supported_model_exts: frozenset[str] = frozenset({".onnx", ".xml"}),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._scheme = theme.scheme
        self._supported_model_exts = {e.lower() for e in supported_model_exts}
        self._viewport = ViewportState()

        self._raw_frame_bgr: np.ndarray | None = None
        self._display_qimage: QImage | None = None
        self._exposure_ev: float = 0.0
        self._prediction: FramePrediction | None = None
        self._show_overlay: bool = True
        self._color_names: tuple[str, ...] = ("蓝", "红", "暗", "混色")
        self._class_names: tuple[str, ...] = ()

        self._panning = False
        self._last_drag_pos = QPointF()

        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        theme.theme_changed.connect(self._on_theme_changed)

    def _on_theme_changed(self, scheme: ColorScheme) -> None:
        self._scheme = scheme
        self.update()

    @property
    def zoom(self) -> float:
        return self._viewport.zoom

    @property
    def exposure_ev(self) -> float:
        return self._exposure_ev

    def set_supported_model_extensions(self, exts: frozenset[str] | set[str]) -> None:
        self._supported_model_exts = {e.lower() for e in exts}

    def set_frame(
        self,
        frame_bgr: np.ndarray | None,
        *,
        reset_zoom: bool = False,
    ) -> None:
        self._raw_frame_bgr = frame_bgr
        if reset_zoom:
            self._viewport.reset()
            self.zoom_changed.emit(self._viewport.zoom)
        self._rebuild_qimage()
        self.update()

    def set_exposure_ev(self, ev: float) -> None:
        clamped = min(max(float(ev), 0.0), 5.0)
        if abs(clamped - self._exposure_ev) < 1e-4:
            return
        self._exposure_ev = clamped
        self._rebuild_qimage()
        self.update()

    def set_prediction(
        self,
        prediction: FramePrediction | None,
        *,
        color_names: Sequence[str] | None = None,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self._prediction = prediction
        if color_names is not None:
            self._color_names = tuple(color_names)
        if class_names is not None:
            self._class_names = tuple(class_names)
        self.update()

    def set_show_overlay(self, visible: bool) -> None:
        if self._show_overlay != bool(visible):
            self._show_overlay = bool(visible)
            self.update()

    def reset_zoom(self) -> None:
        self._viewport.reset()
        self.zoom_changed.emit(self._viewport.zoom)
        self.update()

    def _rebuild_qimage(self) -> None:
        if self._raw_frame_bgr is None:
            self._display_qimage = None
            return
        preview = apply_exposure_preview(self._raw_frame_bgr, self._exposure_ev)
        rgb = np.ascontiguousarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._display_qimage = qimg

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._display_qimage is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        pos = event.position()
        zoom = self._viewport.zoom_at(
            factor,
            pos.x(),
            pos.y(),
            float(self.width()),
            float(self.height()),
            float(self._display_qimage.width()),
            float(self._display_qimage.height()),
        )
        self.zoom_changed.emit(zoom)
        self.update()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self._display_qimage is not None
            and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton)
            and self._viewport.zoom > 1.001
        ):
            self._panning = True
            self._last_drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning and self._display_qimage is not None:
            pos = event.position()
            dx = pos.x() - self._last_drag_pos.x()
            dy = pos.y() - self._last_drag_pos.y()
            self._last_drag_pos = pos
            self._viewport.pan_by(
                dx,
                dy,
                float(self.width()),
                float(self.height()),
                float(self._display_qimage.width()),
                float(self._display_qimage.height()),
            )
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._display_qimage is not None:
            self.reset_zoom()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls() and any(u.isLocalFile() for u in mime.urls()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        path = Path(urls[0].toLocalFile())
        if path.is_file() and path.suffix.lower() in self._supported_model_exts:
            self.model_dropped.emit(path)
        else:
            self.media_dropped.emit(path)
        event.acceptProposedAction()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._scheme.canvas_bg))
        painter.drawRoundedRect(rect, 14.0, 14.0)

        if self._display_qimage is None:
            painter.setPen(QColor(self._scheme.on_surface_variant))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "按 Ctrl+O 打开录像/视频目录，或直接拖入视频目录 / 模型文件 (.onnx / .xml)",
            )
            return

        left, top, draw_w, draw_h, scale = self._viewport.fit_rect(
            float(self.width()),
            float(self.height()),
            float(self._display_qimage.width()),
            float(self._display_qimage.height()),
        )
        painter.setClipRect(rect.adjusted(2.0, 2.0, -2.0, -2.0))
        painter.drawImage(QRectF(left, top, draw_w, draw_h), self._display_qimage)

        if self._show_overlay and self._prediction is not None:
            draw_prediction_overlay(
                painter,
                self._prediction,
                left=left,
                top=top,
                scale=scale,
                draw_w=draw_w,
                draw_h=draw_h,
                color_names=self._color_names,
                class_names=self._class_names,
            )
