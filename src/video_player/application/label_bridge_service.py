"""One-click bridge exporting frames + label_tool_v2 compatible schema v2 JSON sidecars."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from ..domain.models import ExtractionPolicy, FramePrediction
from ..domain.ports import VideoSource
from .extraction_service import save_single_frame

LABEL_V2_SCHEMA_VERSION = 2


def _preset_id_for_plugin(plugin_id: str) -> str:
    if plugin_id == "builtin.armor_v2_11col":
        return "armor_v2"
    if plugin_id == "builtin.shenzhen_0526":
        return "armor_shenzhen_0526"
    return "armor_corners"


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def export_frame_with_label_v2(
    source: VideoSource,
    frame_index: int,
    frame_bgr: np.ndarray,
    prediction: FramePrediction | None,
    *,
    source_root: Path | None,
    images_root: Path,
    labels_root: Path | None = None,
    same_dir_sidecar: bool = False,
    plugin_id: str = "builtin.armor_v2_11col",
    overwrite: bool = True,
) -> tuple[Path, Path]:
    """Export raw frame image and a label_tool_v2 schema_version=2 JSON sidecar.

    Supports both:
    - ``same_dir_sidecar=True``: ``<dir>/<name>.png`` + ``<dir>/<name>.png.json`` with
      ``image.relative_path = "<name>.png"`` (aligned with ``data/workspace/corpus/``).
    - ``same_dir_sidecar=False``: separate ``images_root`` and ``labels_root``.
    """
    resolved_images = images_root.expanduser().resolve()
    img_res = save_single_frame(
        source,
        frame_index,
        frame_bgr,
        source_root=source_root,
        output_root=resolved_images,
        policy=ExtractionPolicy(interval=1, image_format="png", overwrite=overwrite),
    )
    if same_dir_sidecar:
        rel_str = img_res.output_path.name
        label_path = img_res.output_path.parent / f"{img_res.output_path.name}.json"
    else:
        resolved_labels = (
            labels_root.expanduser().resolve()
            if labels_root is not None
            else resolved_images.parent / "labels"
        )
        rel_img = img_res.output_path.relative_to(resolved_images)
        rel_str = rel_img.as_posix()
        label_path = resolved_labels / f"{rel_str}.json"

    preset_id = _preset_id_for_plugin(plugin_id)
    now = datetime.now(UTC).isoformat()
    annotations: list[dict[str, Any]] = []
    if prediction is not None:
        for det in prediction.detections:
            # Skip Shenzhen unknown class 9 when exporting into label_tool_v2 preset
            if plugin_id == "builtin.shenzhen_0526" and det.class_id == 9:
                continue
            if len(det.points) != 4:
                continue
            annotations.append(
                {
                    "id": str(uuid4()),
                    "preset_id": preset_id,
                    "color_id": int(det.color_id),
                    "class_id": int(det.class_id),
                    "points": [[float(x), float(y)] for x, y in det.points],
                    "confidence": float(det.confidence),
                    "source": "model",
                }
            )

    height, width = frame_bgr.shape[:2]
    payload: dict[str, Any] = {
        "schema_version": LABEL_V2_SCHEMA_VERSION,
        "image": {
            "relative_path": rel_str,
            "width": int(width),
            "height": int(height),
        },
        "reviewed": False,
        "created_at": now,
        "updated_at": now,
        "annotations": annotations,
    }
    _atomic_write_json(label_path, payload)
    return img_res.output_path, label_path
