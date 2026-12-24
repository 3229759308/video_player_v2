"""Pure NumPy greedy NMS for xyxy boxes and 4-corner quads."""

from __future__ import annotations

import numpy as np


def _xyxy_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], others[:, 0])
    yy1 = np.maximum(box[1], others[:, 1])
    xx2 = np.minimum(box[2], others[:, 2])
    yy2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(
        0.0, others[:, 3] - others[:, 1]
    )
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    group_keys: np.ndarray | None = None,
) -> list[int]:
    if len(scores) == 0:
        return []
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    order = np.argsort(-scores)
    kept: list[int] = []
    while order.size > 0:
        cur = int(order[0])
        kept.append(cur)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _xyxy_iou(boxes[cur], boxes[rest])
        suppress = (
            (group_keys[rest] == group_keys[cur]) & (ious > iou_threshold)
            if group_keys is not None
            else (ious > iou_threshold)
        )
        order = rest[~suppress]
    return kept


def nms_quads(
    points: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    group_keys: np.ndarray | None = None,
) -> list[int]:
    if len(scores) == 0:
        return []
    boxes = np.concatenate([points.min(axis=1), points.max(axis=1)], axis=-1)
    return nms_boxes(boxes, scores, iou_threshold=iou_threshold, group_keys=group_keys)
