"""Background QThread worker running resumable plugin inference on the open clip."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from ...application.inference_service import ClipInferenceService, InferenceCacheKey
from ...domain.models import FramePrediction
from ...domain.plugin_api import PluginRuntimeOptions
from ...domain.ports import CancelToken, VideoSource


class ClipInferenceWorker(QThread):
    """Runs ClipInferenceService.infer_clip off the GUI thread with incremental batch signals."""

    session_ready = Signal(object, object)  # ActiveSessionHandle, InferenceCacheKey
    batch_ready = Signal(object, object)  # InferenceCacheKey, tuple[FramePrediction, ...]
    failed = Signal(str)

    def __init__(
        self,
        service: ClipInferenceService,
        source: VideoSource,
        model_path: Path,
        *,
        explicit_plugin_id: str,
        options: PluginRuntimeOptions,
        conf_thres: float,
        iou_thres: float,
        restart: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._source = source
        self._model_path = model_path
        self._explicit_plugin_id = explicit_plugin_id
        self._options = options
        self._conf_thres = conf_thres
        self._iou_thres = iou_thres
        self._restart = restart
        self._cancel = CancelToken()

    def request_cancel(self) -> None:
        self._cancel.cancel()
        self.requestInterruption()

    def run(self) -> None:
        try:
            handle = self._service.ensure_session(
                self._model_path,
                explicit_plugin_id=self._explicit_plugin_id,
                options=self._options,
            )
            key = self._service.make_cache_key(
                self._source,
                self._model_path,
                plugin_id=handle.plugin.manifest.plugin_id,
                conf_thres=self._conf_thres,
                iou_thres=self._iou_thres,
            )
            self.session_ready.emit(handle, key)
            if self._cancel.is_cancelled:
                return

            def _emit_batch(
                cache_key: InferenceCacheKey, chunk: tuple[FramePrediction, ...]
            ) -> None:
                self.batch_ready.emit(cache_key, chunk)

            self._service.infer_clip(
                self._source,
                self._model_path,
                explicit_plugin_id=handle.plugin.manifest.plugin_id,
                options=self._options,
                conf_thres=self._conf_thres,
                iou_thres=self._iou_thres,
                restart=self._restart,
                cancel_token=self._cancel,
                on_batch=_emit_batch,
            )
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
