"""
Model 1 — Whole-Body Person Tracker with Stabilised Bounding Boxes
══════════════════════════════════════════════════════════════════════════════
Output per frame: list[PersonTrack(track_id, bbox, confidence)]

PIPELINE
  Raw YOLO .track() result
    │
    ├─ person boxes  ──→ WBF-fuse overlapping boxes  ──→ one box per individual
    │                    (weighted by confidence)         track_id preserved
    │
    ├─ head boxes    ──→ match to best person  ──→ union_box(person ∪ head)
    │                    (IoM + proximity score)     whole body covered
    │
    └─ BBoxSmoother  ──→ EMA blend of current + previous  ──→ stable, firm box
                         position alpha = 0.70  (tracks motion)
                         size alpha     = 0.85  (resists resize jitter)

WHY SEPARATE ALPHAS
  Position must follow the person as they walk — too much smoothing creates
  a "ghost" that lags behind the real body. Size changes far more slowly
  (a person's apparent height doesn't fluctuate frame-to-frame), so a
  higher alpha keeps the box dimensions locked, eliminating the flicker
  caused by partial occlusions and model confidence fluctuations.
══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO


# ── Data Contract ─────────────────────────────────────────────────────────────

@dataclass
class PersonTrack:
    track_id:   int
    bbox:       list[float]   # [x1, y1, x2, y2] — frame coordinates
    confidence: float


# ── Geometry ──────────────────────────────────────────────────────────────────

def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def iom(head, person) -> float:
    """Intersection over Head Area — high when head sits inside person box."""
    ix1, iy1 = max(head[0], person[0]), max(head[1], person[1])
    ix2, iy2 = min(head[2], person[2]), min(head[3], person[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area  = (head[2] - head[0]) * (head[3] - head[1])
    return inter / area if area > 0 else 0.0


def head_person_affinity(head, person) -> float:
    overlap = iom(head, person)
    if overlap > 0.0:
        return overlap
    head_cx            = (head[0] + head[2]) / 2
    p_l, p_t, p_r, p_b = person
    p_w, p_h           = p_r - p_l, p_b - p_t
    if not (p_l - 0.2 * p_w <= head_cx <= p_r + 0.2 * p_w):
        return 0.0
    gap = p_t - head[3]
    if 0.0 <= gap <= 0.30 * p_h:
        return 0.5 * (1.0 - gap / (0.30 * p_h))
    return 0.0


def union_box(a, b) -> list:
    return [min(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), max(a[3],b[3])]


# ── Union-Find ────────────────────────────────────────────────────────────────

def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def cluster_by_overlap(boxes: np.ndarray, threshold: float) -> list[list[int]]:
    n      = len(boxes)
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


# ── Weighted Box Fusion ───────────────────────────────────────────────────────

def weighted_fuse(boxes: np.ndarray, confs: np.ndarray) -> tuple[list, float]:
    w = confs / confs.sum()
    return (w[:, None] * boxes).sum(0).tolist(), float(confs.mean())


# ── BBox Smoother (EMA) ───────────────────────────────────────────────────────

class BBoxSmoother:
    """
    Exponential Moving Average stabiliser for bounding box coordinates.

    Works in [cx, cy, w, h] space — position and size are smoothed
    independently because they have different natural rates of change.

    smoothed_t = alpha * smoothed_(t-1) + (1 - alpha) * raw_t

    alpha = 0.0  →  no smoothing (raw detection every frame)
    alpha = 1.0  →  frozen (never updates)
    """

    def __init__(
        self,
        position_alpha: float = 0.70,   # cx, cy — follows movement
        size_alpha:     float = 0.85,   # w,  h  — resists resize flicker
    ) -> None:
        self._position_alpha = position_alpha
        self._size_alpha     = size_alpha
        self._state: dict[int, np.ndarray] = {}   # track_id → [cx,cy,w,h]

    # ── coordinate helpers ────────────────────────────────────────────────────

    @staticmethod
    def _to_cxywh(bbox) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return np.array([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1], dtype=np.float32)

    @staticmethod
    def _to_xyxy(cxywh) -> list[float]:
        cx, cy, w, h = cxywh
        return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]

    # ── public API ────────────────────────────────────────────────────────────

    def smooth(self, persons: list[PersonTrack]) -> list[PersonTrack]:
        """
        Blend each PersonTrack's bbox with its per-track EMA state.
        New tracks are initialised without smoothing (no cold-start lag).
        Tracks that vanish have their state purged immediately.
        """
        # Purge state for tracks that left the frame
        active = {p.track_id for p in persons}
        for gone in set(self._state) - active:
            del self._state[gone]

        result = []
        for p in persons:
            raw = self._to_cxywh(p.bbox)

            if p.track_id not in self._state:
                # First appearance — anchor to raw detection with no lag
                self._state[p.track_id] = raw
            else:
                prev = self._state[p.track_id]
                smoothed_pos  = self._position_alpha * prev[:2] + (1 - self._position_alpha) * raw[:2]
                smoothed_size = self._size_alpha     * prev[2:] + (1 - self._size_alpha)     * raw[2:]
                self._state[p.track_id] = np.concatenate([smoothed_pos, smoothed_size])

            result.append(PersonTrack(
                track_id   = p.track_id,
                bbox       = self._to_xyxy(self._state[p.track_id]),
                confidence = p.confidence,
            ))

        return result


# ── Core: Build Tracks ────────────────────────────────────────────────────────

_PERSON_CLASS = "person"
_HEAD_CLASS   = "head"


def build_person_tracks(
    result,
    iou_threshold:     float = 0.45,
    head_affinity_min: float = 0.20,
) -> list[PersonTrack]:
    """
    Produce one PersonTrack per individual from a single .track() result.

    Step 1 — Split:  separate person boxes (with track_ids) from head boxes.
    Step 2 — Fuse:   WBF-merge overlapping person boxes → one per individual.
    Step 3 — Absorb: extend each person's bbox to cover their matched head.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes     = result.boxes.xyxy.cpu().numpy()
    confs     = result.boxes.conf.cpu().numpy()
    cls_ids   = result.boxes.cls.cpu().numpy().astype(int)
    names     = result.names
    track_ids = (
        result.boxes.id.cpu().numpy().astype(int)
        if result.boxes.id is not None
        else np.full(len(boxes), -1, dtype=int)
    )

    p_mask = np.array([names[c] == _PERSON_CLASS for c in cls_ids])
    h_mask = np.array([names[c] == _HEAD_CLASS   for c in cls_ids])

    p_boxes, p_confs, p_ids = boxes[p_mask], confs[p_mask], track_ids[p_mask]
    h_boxes, h_confs        = boxes[h_mask],  confs[h_mask]

    persons: list[PersonTrack] = []
    if len(p_boxes) > 0:
        for group in cluster_by_overlap(p_boxes, iou_threshold):
            idx       = np.asarray(group)
            box, conf = weighted_fuse(p_boxes[idx], p_confs[idx])
            best      = idx[np.argmax(p_confs[idx])]
            persons.append(PersonTrack(
                track_id   = int(p_ids[best]),
                bbox       = box,
                confidence = conf,
            ))

    for h_box, h_conf in zip(h_boxes, h_confs):
        scores = [head_person_affinity(h_box.tolist(), p.bbox) for p in persons]
        if not scores:
            continue
        best_i = int(np.argmax(scores))
        if scores[best_i] >= head_affinity_min:
            p            = persons[best_i]
            p.bbox       = union_box(p.bbox, h_box.tolist())
            p.confidence = (p.confidence + float(h_conf)) / 2

    return persons


# ── Rendering ─────────────────────────────────────────────────────────────────

_COLOR = (0, 200, 255)
_FONT  = cv2.FONT_HERSHEY_SIMPLEX


def draw_tracks(frame: np.ndarray, persons: list[PersonTrack]) -> np.ndarray:
    for p in persons:
        x1, y1, x2, y2 = map(int, p.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _COLOR, 2)
        cv2.putText(
            frame, f"#{p.track_id}  {p.confidence:.2f}",
            (x1, max(y1 - 7, 14)), _FONT, 0.55, _COLOR, 2, cv2.LINE_AA,
        )
    return frame
