"""Cross-platform atomic PNG/JPG writer (Unicode/Chinese path safe, no POSIX-only syscalls)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def write_image_atomic(
    target_path: Path,
    frame_bgr: np.ndarray,
    *,
    image_format: str = "png",
    jpeg_quality: int = 95,
    overwrite: bool = False,
    retries: int = 3,
) -> tuple[Path, bool]:
    """Atomically write a BGR frame as PNG or JPG; returns (path, was_written)."""
    path = target_path.expanduser().resolve()
    if not overwrite and path.is_file() and path.stat().st_size > 0:
        return path, False

    path.parent.mkdir(parents=True, exist_ok=True)
    ext = ".jpg" if image_format.lower() == "jpg" else ".png"
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext == ".jpg" else []

    try:
        ok, encoded = cv2.imencode(ext, frame_bgr, encode_params)
    except cv2.error as exc:
        raise ValueError(f"图像编码失败 ({ext}): {exc}") from exc
    if not ok:
        raise ValueError(f"图像编码失败 ({ext})")

    payload = encoded.tobytes()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if hasattr(os, "chmod"):
            with contextlib.suppress(OSError):
                tmp_path.chmod(0o644)

        if not overwrite and path.is_file() and path.stat().st_size > 0:
            return path, False

        last_err: OSError | None = None
        for attempt in range(max(1, retries)):
            try:
                tmp_path.replace(path)
                return path, True
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (2**attempt))
        if last_err is not None:
            raise last_err
        return path, True
    finally:
        tmp_path.unlink(missing_ok=True)
