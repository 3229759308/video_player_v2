"""Unified preprocessing (letterbox / top_left / stretch) and exact inverse point mapping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class PreprocessMeta:
    """Reversible transform mapping model input coordinates back to original image pixels."""

    mode: str
    orig_w: int
    orig_h: int
    input_w: int
    input_h: int
    scale_x: float
    scale_y: float
    pad_left: int = 0
    pad_top: int = 0

    def input_to_orig_points(self, pts: np.ndarray) -> np.ndarray:
        out = np.asarray(pts, dtype=np.float32).copy()
        out[..., 0] = (out[..., 0] - float(self.pad_left)) / float(self.scale_x)
        out[..., 1] = (out[..., 1] - float(self.pad_top)) / float(self.scale_y)
        return out


def prepare_blob(
    frame_bgr: np.ndarray,
    input_hw: tuple[int, int],
    *,
    mode: str = "letterbox",
    rgb: bool = True,
    normalize: bool = True,
    pad_value: int = 114,
) -> tuple[np.ndarray, PreprocessMeta]:
    """Convert HxWx3 BGR frame to [1, 3, H, W] float32 NCHW tensor with reversible metadata."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR frame, got {frame_bgr.shape}")

    orig_h, orig_w = frame_bgr.shape[:2]
    in_h, in_w = int(input_hw[0]), int(input_hw[1])

    if mode == "letterbox":
        scale = min(in_h / float(orig_h), in_w / float(orig_w))
        rw = max(1, round(orig_w * scale))
        rh = max(1, round(orig_h * scale))
        pad_left = (in_w - rw) // 2
        pad_top = (in_h - rh) // 2
        resized = cv2.resize(frame_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((in_h, in_w, 3), pad_value, dtype=np.uint8)
        canvas[pad_top : pad_top + rh, pad_left : pad_left + rw] = resized
        scale_x = scale
        scale_y = scale
    elif mode == "top_left":
        scale = float(np.float32(min(in_h, in_w) / max(orig_h, orig_w)))
        rw = max(1, int(orig_w * scale))
        rh = max(1, int(orig_h * scale))
        resized = cv2.resize(frame_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:rh, :rw] = resized
        scale_x = scale
        scale_y = scale
        pad_left, pad_top = 0, 0
    elif mode == "stretch":
        canvas = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        scale_x = in_w / float(orig_w)
        scale_y = in_h / float(orig_h)
        pad_left, pad_top = 0, 0
    else:
        raise ValueError(f"不支持的预处理模式：{mode}")

    if rgb:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    if normalize:
        blob /= 255.0

    return blob[None, ...], PreprocessMeta(
        mode=mode,
        orig_w=orig_w,
        orig_h=orig_h,
        input_w=in_w,
        input_h=in_h,
        scale_x=scale_x,
        scale_y=scale_y,
        pad_left=pad_left,
        pad_top=pad_top,
    )
