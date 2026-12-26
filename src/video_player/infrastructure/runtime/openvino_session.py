"""OpenVINO 2025.2 CPU runtime wrapper reusable by any plugin."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .probe import _extract_openvino_framework_metadata


class OpenVINORuntimeSession:
    """Compiles .xml IR or .onnx models onto OpenVINO CPU with LATENCY hint."""

    def __init__(self, model_path: Path, *, cpu_threads: int = 0):
        import openvino as ov

        self.model_path = model_path.expanduser().resolve(strict=True)
        core = ov.Core()
        ov_model = core.read_model(str(self.model_path))
        cfg: dict[str, object] = {"PERFORMANCE_HINT": "LATENCY"}
        if cpu_threads > 0:
            cfg["INFERENCE_NUM_THREADS"] = int(cpu_threads)

        self._compiled = core.compile_model(ov_model, "CPU", cfg)
        self._request = self._compiled.create_infer_request()
        self._in_port = self._compiled.input(0)
        self._out_port = self._compiled.output(0)

        pshape = self._in_port.get_partial_shape()
        self.input_shape = tuple(
            int(d.get_length()) if d.is_static else fb
            for d, fb in zip(pshape, (1, 3, 640, 640), strict=False)
        )
        self.input_hw = (self.input_shape[2], self.input_shape[3])
        self.input_dtype = (
            np.dtype(np.float16)
            if self._in_port.get_element_type() == ov.Type.f16
            else np.dtype(np.float32)
        )
        self.backend_name = "OpenVINO CPU"
        self.metadata: dict[str, str] = _extract_openvino_framework_metadata(ov_model)

    def run(self, blob: np.ndarray) -> np.ndarray:
        inp = blob.astype(self.input_dtype, copy=False)
        out = self._request.infer([inp])[self._out_port]
        return np.asarray(out, dtype=np.float32)

    def close(self) -> None:
        self._request = None
        self._compiled = None
