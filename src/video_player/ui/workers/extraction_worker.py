"""Background QThread workers for single-clip and multi-video frame extraction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, QThread, Signal

from ...application.extraction_service import batch_extract_videos, extract_clip_interval
from ...domain.models import ExtractionPolicy, MediaClipInfo
from ...domain.ports import CancelToken, VideoSource


class ClipExtractionWorker(QThread):
    """Runs interval frame extraction for the currently open clip off the GUI thread."""

    progress = Signal(int, int)
    finished_summary = Signal(int, int, bool)  # written, skipped, cancelled
    failed = Signal(str)

    def __init__(
        self,
        source: VideoSource,
        *,
        source_root: Path | None,
        output_root: Path,
        policy: ExtractionPolicy,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._source_root = source_root
        self._output_root = output_root
        self._policy = policy
        self._cancel = CancelToken()

    def request_cancel(self) -> None:
        self._cancel.cancel()
        self.requestInterruption()

    def run(self) -> None:
        last_emit = monotonic()
        last_done = 0
        total_ref = [0]

        def _on_progress(done: int, total: int) -> None:
            nonlocal last_emit, last_done
            total_ref[0] = total
            now = monotonic()
            if done == total or now - last_emit >= 0.08:
                last_emit = now
                last_done = done
                self.progress.emit(done, total)

        try:
            written, skipped, cancelled = extract_clip_interval(
                self._source,
                source_root=self._source_root,
                output_root=self._output_root,
                policy=self._policy,
                cancel_token=self._cancel,
                progress_cb=_on_progress,
            )
            if total_ref[0] and last_done != written + skipped:
                self.progress.emit(written + skipped, total_ref[0])
            self.finished_summary.emit(written, skipped, cancelled)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)


class BatchExtractionWorker(QThread):
    """Runs multi-video parallel batch extraction for BatchExtractDialog."""

    progress = Signal(int, int, str)
    finished_summary = Signal(object)  # BatchExtractionSummary
    failed = Signal(str)

    def __init__(
        self,
        clips: Sequence[MediaClipInfo],
        *,
        source_root: Path | None,
        output_root: Path,
        policy: ExtractionPolicy,
        workers: int = 4,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._clips = list(clips)
        self._source_root = source_root
        self._output_root = output_root
        self._policy = policy
        self._workers = workers
        self._cancel = CancelToken()

    def request_cancel(self) -> None:
        self._cancel.cancel()
        self.requestInterruption()

    def run(self) -> None:
        try:
            summary = batch_extract_videos(
                self._clips,
                source_root=self._source_root,
                output_root=self._output_root,
                policy=self._policy,
                workers=self._workers,
                cancel_token=self._cancel,
                progress_cb=lambda done, total, name: self.progress.emit(done, total, name),
            )
            self.finished_summary.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
