"""ONNX Runtime session wrapper supporting CUDA, DirectML, and throttled CPU fallback."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_CUDA = "CUDAExecutionProvider"
_DML = "DmlExecutionProvider"
_CPU = "CPUExecutionProvider"


def is_cuda_available() -> bool:
    """Return True when ONNX Runtime CUDA provider and an NVIDIA GPU device are available."""
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    if _CUDA not in ort.get_available_providers():
        return False
    if sys.platform.startswith("linux"):
        return Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists()
    return True


class OnnxRuntimeSession:
    """Thread-throttled ONNX Runtime wrapper with explicit GPU -> CPU diagnostics."""

    def __init__(
        self,
        model_path: Path,
        *,
        providers: Sequence[str] = (_CUDA, _DML, _CPU),
        cpu_threads: int = 2,
        thread_spinning: bool = False,
    ):
        import onnxruntime as ort

        self.model_path = model_path.expanduser().resolve(strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(cpu_threads))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        spin = "1" if thread_spinning else "0"
        options.add_session_config_entry("session.intra_op.allow_spinning", spin)
        options.add_session_config_entry("session.inter_op.allow_spinning", spin)

        available = set(ort.get_available_providers())
        requested = [p for p in dict.fromkeys(providers) if p in available]
        if not requested:
            requested = [_CPU] if _CPU in available else list(available)

        if _CUDA in requested:
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                with contextlib.suppress(Exception):
                    preload()

        fallback_note = ""
        try:
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=requested
            )
        except Exception as exc:
            if _CPU not in providers or requested == [_CPU]:
                raise
            fallback_note = f" (回退自 {requested[0]}: {exc.__class__.__name__})"
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=[_CPU]
            )

        disable_fb = getattr(self._session, "disable_fallback", None)
        if callable(disable_fb):
            disable_fb()

        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        self.input_shape = tuple(
            int(d) if isinstance(d, int) and d > 0 else fb
            for d, fb in zip(inp.shape, (1, 3, 640, 640), strict=False)
        )
        self.input_hw = (self.input_shape[2], self.input_shape[3])
        self.input_dtype = (
            np.dtype(np.float16) if inp.type == "tensor(float16)" else np.dtype(np.float32)
        )
        active = self._session.get_providers()[0]
        if _CUDA in requested and active != _CUDA and not fallback_note:
            logger.warning(
                "ONNX Runtime 已请求 %s 但实际回退至 %s（请检查 CUDA/cuDNN 驱动与容器 GPU 挂载）",
                _CUDA,
                active,
            )
            fallback_note = " (CUDA回退)"
        label_map = {_CUDA: "CUDA", _DML: "DirectML", _CPU: "CPU"}
        self.backend_name = f"ORT {label_map.get(active, active)}{fallback_note}"
        self.metadata = dict(self._session.get_modelmeta().custom_metadata_map or {})

    def run(self, blob: np.ndarray) -> np.ndarray:
        inp = blob.astype(self.input_dtype, copy=False)
        out = self._session.run([self._output_name], {self._input_name: inp})[0]
        return np.asarray(out, dtype=np.float32)

    def close(self) -> None:
        self._session = None
