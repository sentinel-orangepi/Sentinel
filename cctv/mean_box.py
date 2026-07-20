from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np


# ── Geometry ──────────────────────────────────────────────────────────────────

def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-Union for two [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# ── Union-Find ─────────────────────────────────────────────────────────────────

def _find(parent: list[int], x: int) -> int:
    """Path-compressed root lookup."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]   # halving compression
        x = parent[x]
    return x


def cluster_by_overlap(boxes: np.ndarray, threshold: float) -> list[list[int]]:
    """
    Returns index-groups where every box in a group overlaps transitively.
    Example: [[0, 2, 4], [1], [3, 5]]  — three separate objects detected.
    """
    n = len(boxes)
    parent = list(range(n))

    for i in range(n):
        for j in range(i + 1, n):
            if iou(boxes[i], boxes[j]) > threshold:
                ri, rj = _find(parent, i), _find(parent, j)
                if ri != rj:
                    parent[ri] = rj

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(parent, i)].append(i)
    return list(groups.values())



# ── Fusion ─────────────────────────────────────────────────────────────────────

def weighted_fuse(
    boxes: np.ndarray,
    confs: np.ndarray,
) -> tuple[list[float], float]:
    """
    Confidence-weighted average of coordinates + mean confidence score.

    Why weighted average and not union?
      Union (outer envelope) over-inflates — it captures every pixel of
      every noisy detection. Weighted average lets the most certain
      detection act as a gravitational center, pulling the result to
      where the model is most sure the object actually is.
    """
    w = confs / confs.sum()                        # normalised weights → sum to 1
    fused_box  = (w[:, None] * boxes).sum(axis=0)  # (4,) weighted centroid
    mean_conf  = float(confs.mean())
    return fused_box.tolist(), mean_conf


# ── Pipeline ───────────────────────────────────────────────────────────────────

Detection = tuple[list[float], float, int, str]   # (box, conf, cls_id, cls_name)


def fuse_detections(result, iou_threshold: float = 0.45) -> list[Detection]:
    """
    Collapse a raw YOLO result into one fused box per object per class.

    Guarantees:
      • A "person" cluster and a "head" cluster never contaminate each other.
      • A single detection passes through unchanged (no information lost).
      • Zero detections return an empty list (no crash).
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes    = result.boxes.xyxy.cpu().numpy()            # (N, 4)  float32
    confs    = result.boxes.conf.cpu().numpy()            # (N,)    float32
    cls_ids  = result.boxes.cls.cpu().numpy().astype(int) # (N,)    int
    names    = result.names                               # dict {id: name}

    fused: list[Detection] = []

    for cls in np.unique(cls_ids):
        mask       = cls_ids == cls
        cls_boxes  = boxes[mask]
        cls_confs  = confs[mask]

        for group in cluster_by_overlap(cls_boxes, iou_threshold):
            idx       = np.asarray(group)
            box, conf = weighted_fuse(cls_boxes[idx], cls_confs[idx])
            fused.append((box, conf, int(cls), names[cls]))

    return fused


# ── Rendering ──────────────────────────────────────────────────────────────────

# Extend this dict to assign per-class colours.
_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person" : (  0, 200, 255),   # amber-yellow
    "head"   : (  0, 255, 128),   # spring-green
}
_FALLBACK_COLOR = (255, 180, 0)


def draw_fused(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    for box, conf, _, name in detections:
        x1, y1, x2, y2 = map(int, box)
        color = _CLASS_COLORS.get(name, _FALLBACK_COLOR)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name}  {conf:.2f}",
            (x1, max(y1 - 7, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA,
        )
    return frame

