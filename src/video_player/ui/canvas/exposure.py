"""Fast LUT preview-only exposure boost (0.0 to 5.0 EV; never mutates saved or inferred frames)."""

from __future__ import annotations

import cv2
import numpy as np


def apply_exposure_preview(frame_bgr: np.ndarray, ev: float) -> np.ndarray:
    """Apply preview-only EV exposure gain (`2^ev`) via uint8 lookup table."""
    clamped = min(max(float(ev), 0.0), 5.0)
    if clamped <= 1e-4:
        return frame_bgr
    gain = 2.0**clamped
    lut = np.clip(np.arange(256, dtype=np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(frame_bgr, lut)
