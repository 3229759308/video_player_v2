"""Cross-platform indexed reader for RMCS paired Bayer record.csv + record.raw recordings."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from ...domain.models import FrameMetadata, MediaKind
from ...domain.timeline import compute_fps

METADATA_FIELDS: tuple[str, ...] = (
    "raw_offset_bytes",
    "raw_size_bytes",
    "width",
    "height",
    "opencv_cvt_color_code",
    "exposure_timestamp_ns",
)

COLOR_CODES: frozenset[int] = frozenset(
    {
        cv2.COLOR_BayerBG2BGR,
        cv2.COLOR_BayerGB2BGR,
        cv2.COLOR_BayerRG2BGR,
        cv2.COLOR_BayerGR2BGR,
        cv2.COLOR_BayerBG2BGR_VNG,
        cv2.COLOR_BayerGB2BGR_VNG,
        cv2.COLOR_BayerRG2BGR_VNG,
        cv2.COLOR_BayerGR2BGR_VNG,
        cv2.COLOR_BayerBG2BGR_EA,
        cv2.COLOR_BayerGB2BGR_EA,
        cv2.COLOR_BayerRG2BGR_EA,
        cv2.COLOR_BayerGR2BGR_EA,
    }
)


def recording_folder(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_file() and resolved.name in {"record.csv", "record.raw"}:
        return resolved.parent
    return resolved


class RawCsvVideoSource:
    """Thread-safe cross-platform Bayer RAW/CSV VideoSource (no Windows os.pread crash)."""

    def __init__(
        self,
        folder: Path,
        *,
        _preloaded: tuple[
            tuple[FrameMetadata, ...], int, tuple[object, ...], tuple[float, ...], float
        ]
        | None = None,
    ):
        self._folder = recording_folder(folder)
        self._raw = (self._folder / "record.raw").open("rb")
        self._lock = Lock()
        self._has_pread = hasattr(os, "pread")

        if _preloaded is not None:
            self._frames, self._skipped, self._signature, self._times, self._fps = _preloaded
            return

        try:
            raw_stat = os.fstat(self._raw.fileno())
            csv_stat = (self._folder / "record.csv").stat()
            self._frames, self._skipped = self._read_metadata(raw_stat.st_size)
        except Exception:
            self._raw.close()
            raise

        self._signature = (
            self._folder,
            *(
                (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                for info in (raw_stat, csv_stat)
            ),
        )
        t0 = self._frames[0].timestamp_ns
        self._times = tuple((f.timestamp_ns - t0) / 1e9 for f in self._frames)
        self._fps = compute_fps([f.timestamp_ns for f in self._frames])

    def _read_metadata(self, raw_size: int) -> tuple[tuple[FrameMetadata, ...], int]:
        frames: list[FrameMetadata] = []
        skipped = 0
        end = 0
        prev_ts = -1

        with (self._folder / "record.csv").open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if set(METADATA_FIELDS).difference(fields):
                raise ValueError("record.csv 缺少必要的图像或时间戳字段")
            for idx, row in enumerate(reader):
                try:
                    frame = FrameMetadata(*(int(row[f]) for f in METADATA_FIELDS))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"第 {idx} 帧的 CSV 元数据无效") from exc
                if (
                    frame.width <= 0
                    or frame.height <= 0
                    or frame.size != frame.width * frame.height
                    or frame.offset < end
                    or frame.color_code not in COLOR_CODES
                ):
                    raise ValueError(f"第 {idx} 帧的 Bayer 图像元数据无效")
                if frame.timestamp_ns <= prev_ts:
                    raise ValueError(f"第 {idx} 帧的曝光时间戳无效或未递增")
                end = frame.offset + frame.size
                prev_ts = frame.timestamp_ns
                if end <= raw_size:
                    frames.append(frame)
                else:
                    skipped += 1

        if not frames:
            raise ValueError("录像没有完整的 RAW 帧")
        return tuple(frames), skipped

    @property
    def path(self) -> Path:
        return self._folder

    @property
    def display_name(self) -> str:
        return self._folder.name

    @property
    def kind(self) -> MediaKind:
        return MediaKind.RAW_CSV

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
        return self._skipped

    @property
    def width(self) -> int:
        return self._frames[0].width

    @property
    def height(self) -> int:
        return self._frames[0].height

    def __len__(self) -> int:
        return len(self._frames)

    def _read_bytes_at(self, offset: int, size: int) -> bytes:
        if self._has_pread:
            return os.pread(self._raw.fileno(), size, offset)
        with self._lock:
            self._raw.seek(offset)
            return self._raw.read(size)

    def read_frame(self, index: int) -> np.ndarray:
        frame = self._frames[index]
        data = self._read_bytes_at(frame.offset, frame.size)
        if len(data) != frame.size:
            raise ValueError(f"第 {index} 帧的 RAW 数据不完整")
        bayer = np.frombuffer(data, dtype=np.uint8).reshape(frame.height, frame.width)
        try:
            return cv2.demosaicing(bayer, frame.color_code)
        except cv2.error as exc:
            raise ValueError(f"第 {index} 帧的 Bayer 转换失败：{exc}") from exc

    def duplicate(self) -> RawCsvVideoSource:
        """Open an independent file handle reusing already-parsed CSV metadata (Windows-safe)."""
        return RawCsvVideoSource(
            self._folder,
            _preloaded=(
                self._frames,
                self._skipped,
                self._signature,
                self._times,
                self._fps,
            ),
        )

    def close(self) -> None:
        self._raw.close()
