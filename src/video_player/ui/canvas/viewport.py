"""Pure cursor-anchored zoom (100%-1000%) and clamped pan viewport math."""

from __future__ import annotations

from dataclasses import dataclass

MIN_ZOOM = 1.0
MAX_ZOOM = 10.0


@dataclass
class ViewportState:
    """Maintains image zoom & pan offsets independent of QWidget state."""

    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    def reset(self) -> None:
        self.zoom = MIN_ZOOM
        self.pan_x = 0.0
        self.pan_y = 0.0

    def fit_rect(
        self,
        widget_w: float,
        widget_h: float,
        img_w: float,
        img_h: float,
    ) -> tuple[float, float, float, float, float]:
        """Return ``(left, top, draw_w, draw_h, total_scale)`` for current zoom & clamped pan."""
        if widget_w <= 0 or widget_h <= 0 or img_w <= 0 or img_h <= 0:
            return 0.0, 0.0, 0.0, 0.0, 1.0
        base_scale = min(widget_w / img_w, widget_h / img_h)
        scale = base_scale * self.zoom
        draw_w = img_w * scale
        draw_h = img_h * scale
        max_pan_x = max(0.0, (draw_w - widget_w) / 2.0)
        max_pan_y = max(0.0, (draw_h - widget_h) / 2.0)
        self.pan_x = min(max(self.pan_x, -max_pan_x), max_pan_x)
        self.pan_y = min(max(self.pan_y, -max_pan_y), max_pan_y)
        left = (widget_w - draw_w) / 2.0 + self.pan_x
        top = (widget_h - draw_h) / 2.0 + self.pan_y
        return left, top, draw_w, draw_h, scale

    def zoom_at(
        self,
        factor: float,
        anchor_x: float,
        anchor_y: float,
        widget_w: float,
        widget_h: float,
        img_w: float,
        img_h: float,
    ) -> float:
        """Zoom around widget coordinate ``(anchor_x, anchor_y)`` keeping that image pixel fixed."""
        if img_w <= 0 or img_h <= 0 or widget_w <= 0 or widget_h <= 0:
            return self.zoom
        old_left, old_top, _, _, old_scale = self.fit_rect(widget_w, widget_h, img_w, img_h)
        img_x = (anchor_x - old_left) / old_scale
        img_y = (anchor_y - old_top) / old_scale

        new_zoom = min(max(self.zoom * factor, MIN_ZOOM), MAX_ZOOM)
        if abs(new_zoom - self.zoom) < 1e-6:
            return self.zoom
        self.zoom = new_zoom
        if self.zoom <= MIN_ZOOM + 1e-6:
            self.reset()
            return self.zoom

        base_scale = min(widget_w / img_w, widget_h / img_h)
        new_scale = base_scale * self.zoom
        new_w = img_w * new_scale
        new_h = img_h * new_scale
        desired_left = anchor_x - img_x * new_scale
        desired_top = anchor_y - img_y * new_scale
        self.pan_x = desired_left - (widget_w - new_w) / 2.0
        self.pan_y = desired_top - (widget_h - new_h) / 2.0
        self.fit_rect(widget_w, widget_h, img_w, img_h)
        return self.zoom

    def pan_by(
        self,
        dx: float,
        dy: float,
        widget_w: float,
        widget_h: float,
        img_w: float,
        img_h: float,
    ) -> None:
        if self.zoom <= MIN_ZOOM + 1e-6:
            return
        self.pan_x += dx
        self.pan_y += dy
        self.fit_rect(widget_w, widget_h, img_w, img_h)
