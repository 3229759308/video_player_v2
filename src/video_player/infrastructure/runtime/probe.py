"""Lightweight model I/O shape & metadata prober for automatic plugin routing."""

from __future__ import annotations

from pathlib import Path

from ...domain.plugin_api import ModelProbe


def _extract_openvino_framework_metadata(model: object) -> dict[str, str]:
    """Read custom key/value metadata stored under OpenVINO `rt_info['framework']`."""
    meta: dict[str, str] = {}
    try:
        rt_info = model.get_rt_info()  # type: ignore[attr-defined]
        if "framework" not in rt_info:
            return meta
        fw = rt_info["framework"]
        for key in fw:
            raw_val = fw[key]
            val = raw_val.value if hasattr(raw_val, "value") else raw_val
            if val is not None:
                meta[str(key)] = str(val)
    except Exception:
        return meta
    return meta


def _probe_openvino(model_path: Path) -> ModelProbe:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(model_path))
    in_shapes = tuple(
        tuple(int(d.get_length()) if d.is_static else None for d in inp.get_partial_shape())
        for inp in model.inputs
    )
    out_shapes = tuple(
        tuple(int(d.get_length()) if d.is_static else None for d in out.get_partial_shape())
        for out in model.outputs
    )
    return ModelProbe(
        extension=model_path.suffix.lower(),
        input_shapes=in_shapes,
        output_shapes=out_shapes,
        metadata=_extract_openvino_framework_metadata(model),
    )


def _probe_onnx(model_path: Path) -> ModelProbe:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    in_shapes = tuple(tuple(inp.shape) for inp in sess.get_inputs())
    out_shapes = tuple(tuple(out.shape) for out in sess.get_outputs())
    meta = dict(sess.get_modelmeta().custom_metadata_map or {})
    return ModelProbe(
        extension=".onnx",
        input_shapes=in_shapes,
        output_shapes=out_shapes,
        metadata=meta,
    )


def probe_model(model_path: Path) -> ModelProbe:
    """Inspect a model's input/output shapes & metadata cleanly without full training deps."""
    resolved = model_path.expanduser().resolve(strict=True)
    ext = resolved.suffix.lower()
    if ext == ".xml":
        return _probe_openvino(resolved)
    if ext == ".onnx":
        try:
            return _probe_onnx(resolved)
        except Exception:
            try:
                return _probe_openvino(resolved)
            except Exception:
                return ModelProbe(extension=ext)
    return ModelProbe(extension=ext)
