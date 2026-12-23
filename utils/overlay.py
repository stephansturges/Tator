"""Overlay drawing helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from utils.coords import _qwen_bbox_to_xyxy, _yolo_to_xyxy


def _agent_detection_center_px(det: Dict[str, Any], img_w: int, img_h: int) -> Optional[Tuple[float, float]]:
    bbox = det.get("bbox_xyxy_px")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bbox_2d = det.get("bbox_2d")
    if isinstance(bbox_2d, (list, tuple)) and len(bbox_2d) >= 4:
        x1, y1, x2, y2 = _qwen_bbox_to_xyxy(img_w, img_h, bbox_2d)
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bbox_yolo = det.get("bbox_yolo")
    if isinstance(bbox_yolo, (list, tuple)) and len(bbox_yolo) >= 4:
        x1, y1, x2, y2 = _yolo_to_xyxy(img_w, img_h, bbox_yolo)
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return None
