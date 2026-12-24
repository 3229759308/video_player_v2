"""Resumable per-clip inference cache with ModelSignature invalidation and instant A/B compare."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np

from ..domain.models import FramePrediction
from ..domain.plugin_api import (
    DetectorPlugin,
    LoadedModelSession,
    ModelSignature,
    PluginRuntimeOptions,
)
from ..domain.ports import CancelToken, VideoSource
from .plugin_manager import PluginManager


@dataclass(frozen=True, slots=True)
class InferenceCacheKey:
    """Cache key uniquely identifying clip, model binary version, plugin, and thresholds."""

    clip_signature: tuple[object, ...]
    model_signature: ModelSignature
    plugin_id: str
    plugin_epoch: int
    conf_thres: float
    iou_thres: float


@dataclass(frozen=True, slots=True)
class InferenceStats:
    """Summary latency & count statistics for a clip inference cache entry."""

    completed_frames: int
    total_frames: int
    mean_ms: float
    p95_ms: float
    total_detections: int


@dataclass
class ActiveSessionHandle:
    """Currently loaded model session bound to one model signature + plugin."""

    model_sig: ModelSignature
    plugin: DetectorPlugin
    session: LoadedModelSession
    plugin_epoch: int
    backend_preference: str


class ClipInferenceService:
    """Manages active model session lifecycle and multi-model prediction caches for `[`/`]` A/B."""

    def __init__(self, plugin_manager: PluginManager, *, max_cached_runs: int = 16) -> None:
        self._plugin_manager = plugin_manager
        self._max_cached_runs = max(1, max_cached_runs)
        self._active: ActiveSessionHandle | None = None
        self._cache: dict[InferenceCacheKey, list[FramePrediction]] = {}
        self._cache_order: list[InferenceCacheKey] = []

    @property
    def active_handle(self) -> ActiveSessionHandle | None:
        return self._active

    def close_active_session(self) -> None:
        if self._active is not None:
            self._active.session.close()
            self._active = None

    def invalidate_after_plugin_reload(self) -> None:
        """Close any session loaded under an older plugin epoch so hot-reloaded code takes effect."""
        if (
            self._active is not None
            and self._active.plugin_epoch != self._plugin_manager.reload_epoch
        ):
            self.close_active_session()

    def ensure_session(
        self,
        model_path: Path,
        *,
        explicit_plugin_id: str = "auto",
        options: PluginRuntimeOptions | None = None,
    ) -> ActiveSessionHandle:
        """Return reusable session or reload cleanly when model file/plugin/backend changes."""
        opts = options or PluginRuntimeOptions()
        model_sig = ModelSignature.from_path(model_path)
        epoch = self._plugin_manager.reload_epoch

        if self._active is not None:
            same_model = self._active.model_sig == model_sig
            same_epoch = self._active.plugin_epoch == epoch
            same_backend = self._active.backend_preference == opts.backend_preference
            same_plugin = (
                explicit_plugin_id in ("", "auto")
                or self._active.plugin.manifest.plugin_id == explicit_plugin_id
            )
            if same_model and same_epoch and same_backend and same_plugin:
                return self._active

        self.close_active_session()
        plugin, session = self._plugin_manager.open_session(
            model_sig.path,
            explicit_plugin_id=explicit_plugin_id,
            options=opts,
        )
        handle = ActiveSessionHandle(
            model_sig=model_sig,
            plugin=plugin,
            session=session,
            plugin_epoch=epoch,
            backend_preference=opts.backend_preference,
        )
        self._active = handle
        return handle

    def make_cache_key(
        self,
        source: VideoSource,
        model_path: Path,
        *,
        plugin_id: str,
        conf_thres: float,
        iou_thres: float,
    ) -> InferenceCacheKey:
        return InferenceCacheKey(
            clip_signature=source.signature,
            model_signature=ModelSignature.from_path(model_path),
            plugin_id=plugin_id,
            plugin_epoch=self._plugin_manager.reload_epoch,
            conf_thres=round(float(conf_thres), 4),
            iou_thres=round(float(iou_thres), 4),
        )

    def get_cached_predictions(self, key: InferenceCacheKey) -> list[FramePrediction] | None:
        return self._cache.get(key)

    def get_prediction_at(self, key: InferenceCacheKey, frame_index: int) -> FramePrediction | None:
        preds = self._cache.get(key)
        if preds is None or frame_index < 0 or frame_index >= len(preds):
            return None
        return preds[frame_index]

    def reset_cache_entry(self, key: InferenceCacheKey) -> None:
        self._cache.pop(key, None)
        if key in self._cache_order:
            self._cache_order.remove(key)

    def append_predictions(
        self,
        key: InferenceCacheKey,
        batch: tuple[FramePrediction, ...] | list[FramePrediction],
    ) -> list[FramePrediction]:
        if key not in self._cache:
            self._cache[key] = []
            self._cache_order.append(key)
            while len(self._cache_order) > self._max_cached_runs:
                oldest = self._cache_order.pop(0)
                self._cache.pop(oldest, None)
        self._cache[key].extend(batch)
        return self._cache[key]

    def stats_for(self, key: InferenceCacheKey, total_frames: int) -> InferenceStats:
        preds = self._cache.get(key, [])
        if not preds:
            return InferenceStats(0, total_frames, 0.0, 0.0, 0)
        latencies = np.asarray([p.infer_ms for p in preds], dtype=np.float64)
        total_dets = sum(len(p.detections) for p in preds)
        return InferenceStats(
            completed_frames=len(preds),
            total_frames=total_frames,
            mean_ms=float(latencies.mean()),
            p95_ms=float(np.percentile(latencies, 95)),
            total_detections=total_dets,
        )

    def infer_clip(
        self,
        source: VideoSource,
        model_path: Path,
        *,
        explicit_plugin_id: str = "auto",
        options: PluginRuntimeOptions | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        restart: bool = False,
        cancel_token: CancelToken | None = None,
        on_batch: Callable[[InferenceCacheKey, tuple[FramePrediction, ...]], None] | None = None,
    ) -> tuple[InferenceCacheKey, ActiveSessionHandle, list[FramePrediction]]:
        """Run resumable (or restarted) full-clip inference using the active plugin session."""
        handle = self.ensure_session(
            model_path,
            explicit_plugin_id=explicit_plugin_id,
            options=options,
        )
        key = self.make_cache_key(
            source,
            model_path,
            plugin_id=handle.plugin.manifest.plugin_id,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
        )
        if restart:
            self.reset_cache_entry(key)

        existing = self._cache.get(key)
        start_idx = len(existing) if existing is not None else 0
        total = len(source)
        if start_idx >= total:
            return key, handle, list(existing or [])

        batch: list[FramePrediction] = []
        last_emit = monotonic()

        with closing(source.duplicate()) as reader:
            for idx in range(start_idx, total):
                if cancel_token is not None and cancel_token.is_cancelled:
                    break
                frame = reader.read_frame(idx)
                pred = handle.session.predict(frame, conf_thres=conf_thres, iou_thres=iou_thres)
                batch.append(pred)
                now = monotonic()
                if len(batch) >= 8 or now - last_emit >= 0.1:
                    chunk = tuple(batch)
                    self.append_predictions(key, chunk)
                    batch.clear()
                    last_emit = now
                    if on_batch is not None:
                        on_batch(key, chunk)

        if batch:
            chunk = tuple(batch)
            self.append_predictions(key, chunk)
            if on_batch is not None:
                on_batch(key, chunk)

        return key, handle, list(self._cache.get(key, []))
