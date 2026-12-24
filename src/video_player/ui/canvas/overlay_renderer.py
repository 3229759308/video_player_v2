"""High-DPI QPainter renderer for armor quads, bboxes, clipped label pills, and custom primitives."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from ...domain.models import FramePrediction, PrimitiveKind, ShapeKind

_COLOR_PALETTE: tuple[QColor, ...] = (
    QColor("#3B82F6"),  # 0: Blue
    QColor("#EF4444"),  # 1: Red
    QColor("#94A3B8"),  # 2: Dark / Off
    QColor("#F59E0B"),  # 3: Mixed / Purple / Extra
)


def _color_for_id(color_id: int) -> QColor:
    if 0 <= color_id < len(_COLOR_PALETTE):
        return _COLOR_PALETTE[color_id]
    return QColor("#39C5BB")


def _format_detection_label(
    color_id: int,
    class_id: int,
    confidence: float,
    label_override: str,
    track_id: int | None,
    color_names: Sequence[str],
    class_names: Sequence[str],
) -> str:
    if label_override:
        base = label_override
    else:
        c_name = color_names[color_id] if 0 <= color_id < len(color_names) else f"C{color_id}"
        k_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"#{class_id}"
        base = f"{c_name} {k_name}"
    if track_id is not None:
        base = f"{base} [T{track_id}]"
    return f"{base} {confidence:.2f}"


def draw_prediction_overlay(
    painter: QPainter,
    prediction: FramePrediction,
    *,
    left: float,
    top: float,
    scale: float,
    draw_w: float,
    draw_h: float,
    color_names: Sequence[str] = ("蓝", "红", "暗", "混色"),
    class_names: Sequence[str] = (),
) -> None:
    """Render detections and plugin-defined OverlayPrimitives mapped into widget coordinates."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def to_pt(x: float, y: float) -> QPointF:
        return QPointF(left + x * scale, top + y * scale)

    font = QFont(painter.font())
    font.setPixelSize(12)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = painter.fontMetrics()

    # 1. Standard Detections (QUAD & BBOX)
    for det in prediction.detections:
        if not det.points:
            continue
        color = _color_for_id(det.color_id)
        mapped = [to_pt(x, y) for x, y in det.points]
        poly = QPolygonF(mapped)

        fill = QColor(color)
        fill.setAlpha(42 if det.shape == ShapeKind.QUAD else 26)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPolygon(poly)

        if det.shape == ShapeKind.QUAD:
            for pt in mapped:
                painter.setPen(QPen(QColor("#FFFFFF"), 1.3))
                painter.setBrush(QBrush(color))
                painter.drawEllipse(pt, 3.3, 3.3)

        # Clipped MD3 label pill kept inside the drawn image rectangle
        text = _format_detection_label(
            det.color_id,
            det.class_id,
            det.confidence,
            det.label_override,
            det.track_id,
            color_names,
            class_names,
        )
        pill_w = fm.horizontalAdvance(text) + 14.0
        pill_h = fm.height() + 6.0
        min_x = min(p.x() for p in mapped)
        min_y = min(p.y() for p in mapped)

        pill_x = min(max(min_x, left + 2.0), max(left + 2.0, left + draw_w - pill_w - 2.0))
        pill_y = min_y - pill_h - 4.0
        if pill_y < top + 2.0:
            pill_y = min(max(min_y + 4.0, top + 2.0), max(top + 2.0, top + draw_h - pill_h - 2.0))

        pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
        bg = QColor(color)
        bg.setAlpha(224)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(pill_rect, 6.0, 6.0)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, text)

    # 2. Custom Plugin Primitives (PnP axes, aimpoints, Kalman tracks, etc.)
    for prim in prediction.primitives:
        color = (
            QColor(prim.color_hex) if QColor.isValidColorName(prim.color_hex) else QColor("#39C5BB")
        )
        mapped = [to_pt(x, y) for x, y in prim.points]
        if not mapped:
            continue
        pen = QPen(color, max(1.0, float(prim.thickness)))
        painter.setPen(pen)
        if prim.kind == PrimitiveKind.POINT:
            painter.setBrush(QBrush(color))
            for pt in mapped:
                painter.drawEllipse(
                    pt, max(3.5, prim.thickness + 1.5), max(3.5, prim.thickness + 1.5)
                )
        elif prim.kind == PrimitiveKind.LINE and len(mapped) >= 2:
            for p1, p2 in pairwise(mapped):
                painter.drawLine(p1, p2)
        elif prim.kind == PrimitiveKind.POLYGON and len(mapped) >= 3:
            fill = QColor(color)
            fill.setAlpha(36)
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(QPolygonF(mapped))
        elif prim.kind == PrimitiveKind.TEXT and prim.text:
            pt = mapped[0]
            w = fm.horizontalAdvance(prim.text) + 12.0
            h = fm.height() + 6.0
            rect = QRectF(pt.x(), pt.y() - h, w, h)
            bg = QColor("#111827")
            bg.setAlpha(205)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(bg))
            painter.drawRoundedRect(rect, 6.0, 6.0)
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, prim.text)

    painter.restore()
