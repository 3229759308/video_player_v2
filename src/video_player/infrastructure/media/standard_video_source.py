"""Standard video file decoder (.mp4/.avi/.mkv/.mov/.webm/.m4v) implementing VideoSource."""

from __future__ import annotations

import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from ...domain.models import MediaKind


class StandardVideoSource:
    """OpenCV-backed VideoSource handling standard videos including 0-frame-count AVIs."""

    def __init__(
        self,
        video_path: Path,
        *,
        _meta: tuple[int, int, int, float, tuple[object, ...]] | None = None,
    ):
        self._path = video_path.expanduser().resolve(strict=True)
        self._lock = Lock()
        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"无法打开视频文件：{self._path}")

        self._cursor = 0

        if _meta is not None:
            self._frame_count, self._width, self._height, self._fps, self._signature = _meta
        else:
            st = self._path.stat()
            self._signature = (self._path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
            self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            est = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            count = int(est) if (math.isfinite(est) and est > 0) else 0
            if count == 0:
                # Fallback for AVIs reporting 0 nominal frame count: sequential grab count
                while self._cap.grab():
                    count += 1
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if count == 0:
                self._cap.release()
                raise ValueError(f"视频没有可解码的帧：{self._path}")
            self._frame_count = count

            if self._width <= 0 or self._height <= 0:
                ok, sample = self._cap.read()
                if ok and sample is not None:
                    self._height, self._width = sample.shape[:2]
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        inv_fps = 1.0 / max(self._fps, 1e-6)
        self._times = tuple(i * inv_fps for i in range(self._frame_count))

    @property
    def path(self) -> Path:
        return self._path

    @property
    def display_name(self) -> str:
        return self._path.stem

    @property
    def kind(self) -> MediaKind:
        return MediaKind.STANDARD_VIDEO

    @property
    def signature(self) -> tuple[object, ...]:
        return self._signature

    @property
    def times(self) -> tuple[float, ...]:
        return self._times

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def skipped_frames(self) -> int:
        return 0

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def __len__(self) -> int:
        return self._frame_count

    def read_frame(self, index: int) -> np.ndarray:
        if not (0 <= index < self._frame_count):
            raise IndexError(f"帧索引 {index} 越界 (总帧数 {self._frame_count})")
        with self._lock:
            if index != self._cursor:
                # Fast grab-skip for small forward jumps; seek otherwise
                if 0 < (index - self._cursor) <= 15:
                    while self._cursor < index:
                        if not self._cap.grab():
                            break
                        self._cursor += 1
                else:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
                    self._cursor = index
            ok, frame = self._cap.read()
            if not ok or frame is None:
                # Re-attempt exact seek once for codecs with imprecise seeking
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise ValueError(f"无法解码视频第 {index} 帧：{self._path.name}")
            self._cursor = index + 1
            return frame

    def duplicate(self) -> StandardVideoSource:
        return StandardVideoSource(
            self._path,
            _meta=(self._frame_count, self._width, self._height, self._fps, self._signature),
        )

    def close(self) -> None:
        with self._lock:
            self._cap.release()
