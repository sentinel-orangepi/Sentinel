"""
domain.py — The single source of truth for every data contract in the pipeline.

If you need to understand what flows between stages, read this file first.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np


class ThreatLevel(Enum):
    CLEAR    = auto()
    ADVISORY = auto()   # object detected in frame, not on person
    WARNING  = auto()   # object detected on or held by a tracked person
    CRITICAL = auto()   # high-confidence weapon on a tracked person


@dataclass(frozen=True)
class BBox:
    """Immutable bounding box in absolute pixel coordinates."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """Extract the region this box describes from a frame."""
        return frame[self.y1:self.y2, self.x1:self.x2]

    def translate(self, dx: int, dy: int) -> BBox:
        """Shift this box by an offset — used to map crop-local coords back to frame coords."""
        return BBox(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def iou(self, other: BBox) -> float:
        """Intersection-over-Union with another box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def clamp(self, frame_w: int, frame_h: int) -> BBox:
        """Ensure this box stays within frame boundaries."""
        return BBox(
            max(0, self.x1), max(0, self.y1),
            min(frame_w, self.x2), min(frame_h, self.y2),
        )

def ioa(self, other: BBox) -> float:
        """
        Intersection over Area of THIS box. 
        Crucial for small objects (weapons) overlapping large objects (people).
        """
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        return intersection / self.area if self.area > 0 else 0.0

@dataclass
class PersonTrack:
    """
    Output of Model 1. One entry per tracked person in the frame.
    `track_id` is stable across frames for the lifetime of a track.
    """
    track_id:   int
    bbox:       BBox
    confidence: float
    keypoints:  Optional[np.ndarray] = None


@dataclass
class Detection:
    """
    Output of Model 2. One entry per detected object.
    `associated_person_id` is set by the association stage, not by the model itself.
    """
    object_class:          str
    bbox:                  BBox           # always in full-frame coordinates
    confidence:            float
    source:                str            # "frame" | "person_crop"
    associated_person_id:  Optional[int] = None


@dataclass
class FrameIntelligence:
    """
    The complete, assembled intelligence report for one frame.
    This is what the action layer consumes.
    """
    frame_idx:   int
    frame:       np.ndarray
    persons:     list[PersonTrack]
    detections:  list[Detection]
    threat:      ThreatLevel = ThreatLevel.CLEAR
    alerts:      list[str]   = field(default_factory=list)
    

#  python main.py --video weapon-2.mp4 --person-model person-intelligence.pt --object-model object-intelligence.pt