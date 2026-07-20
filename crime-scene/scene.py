"""
scene.py — The global scene graph.

This is the memory of the system. Rather than evaluating one frame in isolation,
the scene accumulates observations over time and represents the full state of
every entity in the environment: who is present, what they hold, how they move,
and for how long.

Architecture: Entity-Component.
  ScenePerson and SceneObject are entities.
  Their attributes (HeldObject, PositionSample, HeadRegion) are components.
  The Scene assembles them into a queryable world model.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from domain import BBox, ThreatLevel

# ─── Components ───────────────────────────────────────────────────────────────


@dataclass
class PositionSample:
    """One observed position of an entity at a specific frame."""

    frame_idx: int
    bbox: BBox


@dataclass
class HeadRegion:
    """
    The inferred head region for a person — derived from the top ~20% of
    their bounding box. A stand-in until a dedicated head-pose model is wired in.
    Useful for proximity checks and future gaze estimation.
    """

    bbox: BBox
    frame_idx: int

    @classmethod
    def from_person_bbox(cls, bbox: BBox, frame_idx: int) -> HeadRegion:
        head_height = max(1, int(bbox.height * 0.22))
        return cls(
            bbox=BBox(bbox.x1, bbox.y1, bbox.x2, bbox.y1 + head_height),
            frame_idx=frame_idx,
        )


@dataclass
class HeldObject:
    """
    An object associated with a specific person — either by spatial overlap
    on the full frame, or by detection within their person crop.
    Tracks persistence: how long has this object been observed on this person.
    """

    object_class: str
    confidence: float
    bbox: BBox
    source: str  # "frame" | "person_crop"
    first_detected_frame: int
    last_detected_frame: int

    @property
    def frames_held(self) -> int:
        return self.last_detected_frame - self.first_detected_frame + 1

    def update(self, confidence: float, bbox: BBox, frame_idx: int) -> None:
        """Refresh with the latest observation."""
        self.confidence = max(self.confidence, confidence)  # keep peak conf
        self.bbox = bbox
        self.last_detected_frame = frame_idx


@dataclass
class SceneObject:
    """
    An object detected in the scene but not attributed to any person.
    Persists in the scene until it hasn't been seen for `stale_after` frames.
    """

    object_class: str
    confidence: float
    bbox: BBox
    first_detected_frame: int
    last_detected_frame: int

    def is_stale(self, current_frame: int, stale_after: int = 30) -> bool:
        return (current_frame - self.last_detected_frame) > stale_after

    def update(self, confidence: float, bbox: BBox, frame_idx: int) -> None:
        self.confidence = max(self.confidence, confidence)
        self.bbox = bbox
        self.last_detected_frame = frame_idx


# ─── Primary Entity ───────────────────────────────────────────────────────────

_HISTORY_DEPTH = 90  # ~3 seconds at 30fps


@dataclass
class ScenePerson:
    """
    A tracked person. The central entity in the scene graph.

    Attributes are updated every frame the person is visible.
    When a person disappears (track lost), their entry is retained briefly
    before being evicted — allowing re-identification on re-entry.
    """

    track_id: int
    first_seen_frame: int
    last_seen_frame: int
    confidence: float
    bbox: BBox

    # Components
    head: Optional[HeadRegion] = None
    held_objects: dict[str, HeldObject] = field(default_factory=dict)
    position_history: deque[PositionSample] = field(
        default_factory=lambda: deque(maxlen=_HISTORY_DEPTH)
    )

    # Derived — written by SceneEvaluator, read by actions
    threat_score: float = 0.0
    threat_level: ThreatLevel = ThreatLevel.CLEAR
    is_stationary: bool = False

    # New Behavioral Components
    a6_scanning_score: float = 0.0
    a11_shift_score: float = 0.0
    b5_grip_score: float = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    kpt_history: deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=30)  # ~1 second window
    )

    def observe(
        self,
        bbox: BBox,
        confidence: float,
        frame_idx: int,
        keypoints: Optional[np.ndarray] = None,
    ) -> None:
        """Merge a fresh Model 1 observation into this person's state."""
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen_frame = frame_idx
        self.head = HeadRegion.from_person_bbox(bbox, frame_idx)
        self.position_history.append(PositionSample(frame_idx, bbox))

        if keypoints is not None:
            self.kpt_history.append(keypoints)
            self._update_behavioral_signals()

        self._update_motion()

    def observe_object(
        self,
        object_class: str,
        confidence: float,
        bbox: BBox,
        source: str,
        frame_idx: int,
    ) -> None:
        """Associate a detected object with this person, or refresh if already known."""
        key = object_class.lower()
        if key in self.held_objects:
            self.held_objects[key].update(confidence, bbox, frame_idx)
        else:
            self.held_objects[key] = HeldObject(
                object_class=object_class,
                confidence=confidence,
                bbox=bbox,
                source=source,
                first_detected_frame=frame_idx,
                last_detected_frame=frame_idx,
            )

    def evict_stale_objects(self, current_frame: int, stale_after: int = 15) -> None:
        """Remove held objects that haven't been seen recently."""
        self.held_objects = {
            k: v
            for k, v in self.held_objects.items()
            if (current_frame - v.last_detected_frame) <= stale_after
        }

    def _update_behavioral_signals(self) -> None:
        if len(self.kpt_history) < 5:
            return

        current = self.kpt_history[-1]
        previous = self.kpt_history[-2]

        # ─── A6: Head Scanning (Lateral nose velocity relative to shoulder baseline) ───
        # Nose index = 0, Left Shoulder = 5, Right Shoulder = 6
        if current[0, 2] > 0.5 and current[5, 2] > 0.5 and current[6, 2] > 0.5:
            shoulder_center_curr = (current[5, 0] + current[6, 0]) / 2
            shoulder_center_prev = (previous[5, 0] + previous[6, 0]) / 2

            # Distance of nose from torso midline
            offset_curr = current[0, 0] - shoulder_center_curr
            offset_prev = previous[0, 0] - shoulder_center_prev

            # Lateral delta over time indicates head panning
            self.a6_scanning_score = abs(offset_curr - offset_prev) / max(
                1, self.bbox.width
            )

        # ─── A11: Weight Shifting (Oscillation of Hip Midpoint over Ankle Midpoint) ───
        # Left Hip = 11, Right Hip = 12, Left Ankle = 15, Right Ankle = 16
        if current[11, 2] > 0.5 and current[12, 2] > 0.5:
            hip_center = (current[11, 0] + current[12, 0]) / 2
            ankle_center = hip_center  # Fallback
            if current[15, 2] > 0.5 and current[16, 2] > 0.5:
                ankle_center = (current[15, 0] + current[16, 0]) / 2

            # Keep track of relative sway alignment
            sway = abs(hip_center - ankle_center) / max(1, self.bbox.width)
            self.a11_shift_score = 0.9 * self.a11_shift_score + 0.1 * sway

        # ─── B5: Grip Posture (Proximity of wrists to hip boundaries) ───
        # Left Wrist = 9, Right Wrist = 10
        if current[9, 2] > 0.5 or current[10, 2] > 0.5:
            hip_y = (
                (current[11, 1] + current[12, 1]) / 2
                if (current[11, 2] > 0.5)
                else self.bbox.y1 + (self.bbox.height * 0.6)
            )

            # Proximity check: Is either wrist pinned statically near the waistband?
            left_wrist_dist = (
                abs(current[9, 1] - hip_y) / max(1, self.bbox.height)
                if current[9, 2] > 0.5
                else 1.0
            )
            right_wrist_dist = (
                abs(current[10, 1] - hip_y) / max(1, self.bbox.height)
                if current[10, 2] > 0.5
                else 1.0
            )

            # Lower distances mean a tighter waist/pocket grip posture
            proximity = min(left_wrist_dist, right_wrist_dist)
            self.b5_grip_score = 1.0 - min(1.0, proximity * 4.0)

    # ── Derived Properties ────────────────────────────────────────────────────

    @property
    def frames_in_scene(self) -> int:
        return self.last_seen_frame - self.first_seen_frame + 1

    @property
    def most_dangerous_object(self) -> Optional[HeldObject]:
        from scene_evaluator import THREAT_CLASSES

        threat_objects = [
            obj for key, obj in self.held_objects.items() if key in THREAT_CLASSES
        ]
        return max(threat_objects, key=lambda o: o.confidence, default=None)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_motion(self) -> None:
        if len(self.position_history) < 10:
            self.is_stationary = False
            return
        # Compare the center of the oldest and newest sample in our window
        oldest = self.position_history[0].bbox
        newest = self.position_history[-1].bbox
        cx_delta = abs((oldest.x1 + oldest.x2) / 2 - (newest.x1 + newest.x2) / 2)
        cy_delta = abs((oldest.y1 + oldest.y2) / 2 - (newest.y1 + newest.y2) / 2)
        # Stationary if moved less than 4% of own width/height
        self.is_stationary = (
            cx_delta < newest.width * 0.04 and cy_delta < newest.height * 0.04
        )


# ─── The Scene ────────────────────────────────────────────────────────────────


@dataclass
class SceneEvent:
    """An immutable record of a significant state change in the scene."""

    frame_idx: int
    timestamp: float
    event_type: str  # "person_entered", "weapon_detected", "threat_escalated" …
    description: str
    person_id: Optional[int] = None
    object_class: Optional[str] = None


class Scene:
    """
    The global, mutable state of the observed environment.

    This is the single source of truth. The pipeline writes into it each frame;
    the evaluator and action layers read from it.

    It is intentionally not a dataclass — it owns mutation logic.
    """

    def __init__(self, evict_person_after: int = 60) -> None:
        self.persons: dict[int, ScenePerson] = {}
        self.unattributed_objects: list[SceneObject] = []
        self.events: list[SceneEvent] = []
        self.current_frame: int = 0
        self.threat_level: ThreatLevel = ThreatLevel.CLEAR
        self._evict_after: int = evict_person_after

    # ── Write API (called by SceneUpdater) ────────────────────────────────────

    def upsert_person(
        self,
        track_id: int,
        bbox: BBox,
        confidence: float,
        frame_idx: int,
        keypoints: Optional[np.ndarray] = None,
    ) -> ScenePerson:
        if track_id not in self.persons:
            person = ScenePerson(
                track_id=track_id,
                first_seen_frame=frame_idx,
                last_seen_frame=frame_idx,
                confidence=confidence,
                bbox=bbox,
            )
            self.persons[track_id] = person
            self._emit(
                "person_entered",
                f"Person #{track_id} entered the scene",
                frame_idx,
                person_id=track_id,
            )
        else:
            person = self.persons[track_id]

        person.observe(bbox, confidence, frame_idx, keypoints)
        return person

    def attribute_object_to_person(
        self,
        person_id: int,
        object_class: str,
        confidence: float,
        bbox: BBox,
        source: str,
        frame_idx: int,
    ) -> None:
        person = self.persons.get(person_id)
        if person is None:
            return
        is_new = object_class.lower() not in person.held_objects
        person.observe_object(object_class, confidence, bbox, source, frame_idx)
        if is_new:
            self._emit(
                "object_attributed",
                f"'{object_class}' associated with person #{person_id} via {source}",
                frame_idx,
                person_id=person_id,
                object_class=object_class,
            )

    def add_unattributed_object(
        self,
        object_class: str,
        confidence: float,
        bbox: BBox,
        frame_idx: int,
    ) -> None:
        # Merge with existing nearby unattributed object of the same class
        for existing in self.unattributed_objects:
            if (
                existing.object_class.lower() == object_class.lower()
                and existing.bbox.iou(bbox) > 0.30
            ):
                existing.update(confidence, bbox, frame_idx)
                return
        self.unattributed_objects.append(
            SceneObject(
                object_class=object_class,
                confidence=confidence,
                bbox=bbox,
                first_detected_frame=frame_idx,
                last_detected_frame=frame_idx,
            )
        )

    def advance(self, frame_idx: int) -> None:
        """
        Called once per frame after all updates are applied.
        Evicts ghosts and cleans up stale data.
        """
        self.current_frame = frame_idx

        # Evict persons not seen recently
        ghost_ids = [
            pid
            for pid, p in self.persons.items()
            if (frame_idx - p.last_seen_frame) > self._evict_after
        ]
        for pid in ghost_ids:
            self._emit(
                "person_exited",
                f"Person #{pid} left the scene",
                frame_idx,
                person_id=pid,
            )
            del self.persons[pid]

        # Evict stale held objects on active persons
        for person in self.persons.values():
            person.evict_stale_objects(frame_idx)

        # Evict stale unattributed objects
        self.unattributed_objects = [
            obj for obj in self.unattributed_objects if not obj.is_stale(frame_idx)
        ]

    # ── Read API (called by evaluator and actions) ────────────────────────────

    def persons_with_threat(self) -> list[ScenePerson]:
        return [p for p in self.persons.values() if p.threat_level != ThreatLevel.CLEAR]

    def recent_events(self, last_n: int = 10) -> list[SceneEvent]:
        return self.events[-last_n:]

    def summary(self) -> dict:
        """A serialisable snapshot of the scene — useful for logging or webhooks."""
        return {
            "frame": self.current_frame,
            "threat": self.threat_level.name,
            "persons": [
                {
                    "id": p.track_id,
                    "threat_level": p.threat_level.name,
                    "threat_score": float(p.threat_score),  # Cast to native float
                    "stationary": p.is_stationary,
                    "frames_held": p.frames_in_scene,
                    "behavior": {
                        "scanning_a6": float(round(p.a6_scanning_score, 3)),
                        "shifting_a11": float(round(p.a11_shift_score, 3)),
                        "grip_b5": float(round(p.b5_grip_score, 3)),
                    },
                    "held_objects": [
                        {
                            "class": o.object_class,
                            "confidence": float(round(o.confidence, 3)),
                            "frames_held": o.frames_held,
                        }
                        for o in p.held_objects.values()
                    ],
                }
                for p in self.persons.values()
            ],
            "unattributed_objects": [
                {"class": o.object_class, "confidence": float(round(o.confidence, 3))}
                for o in self.unattributed_objects
            ],
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _emit(
        self,
        event_type: str,
        description: str,
        frame_idx: int,
        person_id: Optional[int] = None,
        object_class: Optional[str] = None,
    ) -> None:
        self.events.append(
            SceneEvent(
                frame_idx=frame_idx,
                timestamp=time.monotonic(),
                event_type=event_type,
                description=description,
                person_id=person_id,
                object_class=object_class,
            )
        )
