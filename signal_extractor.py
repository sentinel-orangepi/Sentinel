"""
Stage 3 of the Sentinel pipeline — Signal Extraction.

Consumes YOLO26 detections and accumulated event state to produce
a list[ActiveSignal] ready for compute_score().

Each evaluator is a pure function: (FrameState, EventState) → list[ActiveSignal].
They run independently and are composed by extract_signals().
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from score_engine import ActiveSignal, SIGNALS


# ── Frame and Event State ─────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    x1: float; y1: float; x2: float; y2: float
    confidence: float = 1.0
    label: str = "person"

    @property
    def width(self) -> float: return self.x2 - self.x1

    @property
    def height(self) -> float: return self.y2 - self.y1

    @property
    def area(self) -> float: return self.width * self.height

    @property
    def cx(self) -> float: return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float: return (self.y1 + self.y2) / 2

    @property
    def aspect_ratio(self) -> float:
        return self.height / self.width if self.width > 0 else 0


@dataclass
class FrameState:
    """Everything known about a single captured frame."""
    frame_id:        int
    timestamp:       float
    frame_width:     int
    frame_height:    int

    # YOLO detections
    person_boxes:    list[BoundingBox] = field(default_factory=list)
    object_boxes:    list[BoundingBox] = field(default_factory=list)  # bags, tools, etc.

    # Sensor data
    distance_m:      float | None = None   # ultrasonic reading
    brightness:      float = 1.0           # 0=dark, 1=bright (frame luminance proxy)
    contrast:        float = 1.0           # frame contrast score

    # Zone config (from deployment config, not detected)
    zone_id:         str = "front"        # front / side / rear / roof
    entry_x:         float = 0.5          # entry point x as fraction of frame width
    entry_y:         float = 1.0          # entry point y as fraction of frame height


@dataclass
class EventState:
    """Accumulated state across all frames in this event."""
    event_id:            str
    zone_id:             str
    started_at:          float = field(default_factory=time.monotonic)

    # Frame history (ring buffer of last N positions)
    position_history:    list[tuple[float, float]] = field(default_factory=list)
    dwell_seconds:       float = 0.0
    approach_retreats:   int   = 0
    re_entry_count:      int   = 0
    frame_count:         int   = 0

    # Object tracking
    bag_arrived:         bool  = False
    bag_departed:        bool  = False
    object_left_behind:  bool  = False

    # Group detection
    group_count:         int   = 1

    # Historical (from SQLite — passed in by Stage 3 caller)
    zone_high_events_24h: int  = 0
    zone_events_last_10m:  int = 0

    # Uniform detection
    uniform_detected:    bool  = False
    uniform_matches_role: bool = False

    def duration_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def add_position(self, cx: float, cy: float) -> None:
        self.position_history.append((cx, cy))
        if len(self.position_history) > 30:  # keep last 30 positions
            self.position_history.pop(0)


# ── Evaluator Protocol ────────────────────────────────────────────────────────

class Evaluator(Protocol):
    def __call__(self, frame: FrameState, event: EventState) -> list[ActiveSignal]: ...


# ── Individual Evaluators ─────────────────────────────────────────────────────

def _behavioural_evaluator(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Derives motion-based signals from bounding box trajectory.
    Computes velocity, approach vector, dwell, and head orientation proxy.
    """
    signals: list[ActiveSignal] = []
    now = time.monotonic()

    if not frame.person_boxes:
        return signals

    primary = frame.person_boxes[0]
    pos_history = event.position_history

    # A1 — Transit deviation: subject not moving purposefully toward exit
    if len(pos_history) >= 5:
        start = pos_history[-5]
        end   = (primary.cx, primary.cy)
        dx = abs(end[0] - start[0])
        dy = abs(end[1] - start[1])
        if dx < 0.02 and dy < 0.02:  # barely moving
            signals.append(ActiveSignal(SIGNALS["A9"], now))  # loitering confirmed
        elif _is_circling(pos_history):
            signals.append(ActiveSignal(SIGNALS["A3"], now))

    # A2 / A2+ — Dwell near entry
    entry_dist = _dist_to_entry(primary, frame)
    if entry_dist < 0.15:  # within 15% of frame from entry
        if event.dwell_seconds >= 60:
            signals.append(ActiveSignal(SIGNALS["A2+"], now))
        elif event.dwell_seconds >= 15:
            signals.append(ActiveSignal(SIGNALS["A2"], now))

    # A4 / A4+ — Approach-retreat cycles
    if event.approach_retreats >= 2:
        signals.append(ActiveSignal(SIGNALS["A4+"], now))
    elif event.approach_retreats == 1:
        signals.append(ActiveSignal(SIGNALS["A4"], now))

    # A5 — Property-facing stillness (low aspect ratio change, facing entry)
    if event.dwell_seconds > 10 and entry_dist < 0.3:
        signals.append(ActiveSignal(SIGNALS["A5"], now))

    # A6 — Environmental scanning head movement (aspect ratio oscillation proxy)
    if len(pos_history) >= 8 and _has_scanning_motion(pos_history):
        signals.append(ActiveSignal(SIGNALS["A6"], now))

    # A7 — Velocity spike: sudden deceleration near entry
    if len(pos_history) >= 3:
        vel = _velocity(pos_history[-3], pos_history[-1])
        if vel < 0.003 and entry_dist < 0.2 and event.frame_count > 3:
            signals.append(ActiveSignal(SIGNALS["A7"], now))

    # A8 — Re-entry ×2+
    if event.re_entry_count >= 2:
        signals.append(ActiveSignal(SIGNALS["A8"], now))

    # A10 — Camera evasion / shadow-seeking
    # Proxy: subject stays near frame edge or low-brightness region
    near_edge = primary.cx < 0.1 or primary.cx > 0.9
    if near_edge and frame.brightness < 0.4:
        signals.append(ActiveSignal(SIGNALS["A10"], now))

    # A11 — Restless weight-shifting (bounding box width oscillation)
    if len(pos_history) >= 6 and _has_micro_oscillation(pos_history):
        signals.append(ActiveSignal(SIGNALS["A11"], now))

    # A12 — Coordinated group movement
    if event.group_count >= 3:
        signals.append(ActiveSignal(SIGNALS["A12"], now))

    # E1 — Dwell anomalous for zone
    if event.dwell_seconds > 30 and frame.zone_id == "front":
        signals.append(ActiveSignal(SIGNALS["E1"], now))
    elif event.dwell_seconds > 15 and frame.zone_id in ("rear", "roof"):
        signals.append(ActiveSignal(SIGNALS["E1"], now))

    # E2 — Session extension (re-entry detected)
    if event.re_entry_count >= 1:
        signals.append(ActiveSignal(SIGNALS["E2"], now))

    # E4 — Event time clustering
    if event.zone_events_last_10m >= 3:
        signals.append(ActiveSignal(SIGNALS["E4"], now))

    return signals


def _object_evaluator(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Analyses objects within and adjacent to the person bounding box.
    Detects weapon silhouettes, bag state, grip posture.
    """
    signals: list[ActiveSignal] = []
    now = time.monotonic()

    for obj in frame.object_boxes:
        label = obj.label.lower()

        # B1 — Rigid elongated object
        if label in ("bat", "pipe", "rod", "stick") or (
            obj.aspect_ratio > 3.5 and obj.area < 0.02
        ):
            signals.append(ActiveSignal(SIGNALS["B1"], now))

        # B2 — Bag arrived without departure
        if label in ("bag", "backpack", "suitcase") and event.bag_arrived and not event.bag_departed:
            signals.append(ActiveSignal(SIGNALS["B2"], now))

        # B3 — Unattended object (object present, no person bounding box)
        if event.object_left_behind and not frame.person_boxes:
            signals.append(ActiveSignal(SIGNALS["B3"], now))

        # B4 — Concealed weapon silhouette
        if label in ("gun", "pistol", "knife", "weapon"):
            signals.append(ActiveSignal(SIGNALS["B4"], now))

        # B5 — Tactical grip posture (YOLO class heuristic)
        if label in ("bat", "pipe") and frame.person_boxes:
            person = frame.person_boxes[0]
            # Object near upper half of person box = held/striking posture
            if obj.cy < person.cy:
                signals.append(ActiveSignal(SIGNALS["B5"], now))

        # B6 — Spray can directed at surface
        if label in ("spray", "can") and frame.person_boxes:
            signals.append(ActiveSignal(SIGNALS["B6"], now))

        # B7 — Forced entry tool
        if label in ("crowbar", "bolt_cutter", "drill", "axe", "hammer"):
            signals.append(ActiveSignal(SIGNALS["B7"], now))

        # B9 — Filming security fixtures (phone held up, near camera angle)
        if label in ("cell phone", "camera") and frame.person_boxes:
            person = frame.person_boxes[0]
            if obj.cy < person.cy - 0.05:  # held above mid-body
                signals.append(ActiveSignal(SIGNALS["B9"], now))

    # B8 — Concealment garment + carried item
    if frame.person_boxes and frame.object_boxes:
        person = frame.person_boxes[0]
        bulk_ratio = person.width / max(person.height, 0.01)
        if bulk_ratio > 0.45:  # unusually wide silhouette = heavy/padded clothing
            signals.append(ActiveSignal(SIGNALS["B8"], now))

    return signals


def _clothing_evaluator(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Analyses clothing signals from person bounding box properties.
    Uses aspect ratio and fill ratio as proxies (full CV analysis in production).
    """
    signals: list[ActiveSignal] = []
    now = time.monotonic()

    if not frame.person_boxes:
        return signals

    # C1 — Face occlusion: head region fill ratio
    # In production: run a face detection sub-model on upper 20% of person box.
    # Here: low brightness in upper zone + low frame contrast = likely occluded.
    if frame.brightness < 0.35 or frame.contrast < 0.3:
        signals.append(ActiveSignal(SIGNALS["C1"], now))

    # C2 — Contextually inappropriate clothing weight
    # Proxy: season/temperature sensor or frame brightness (heavy clothing in summer)
    # Placeholder — requires deployment-time context injection

    # C3 — All-dark ensemble (frame luminance of person region)
    if frame.brightness < 0.25:
        signals.append(ActiveSignal(SIGNALS["C3"], now))

    # C4 / G3 — Uniform detection
    if event.uniform_detected:
        if event.uniform_matches_role:
            signals.append(ActiveSignal(SIGNALS["C4"], now))
        # G3 mismatch handled in Context.uniform_mismatches — no additive signal

    return signals


def _spatial_evaluator(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Computes proximity and spatial relationship signals.
    Reads distance sensor and maps to zone geometry.
    """
    signals: list[ActiveSignal] = []
    now = time.monotonic()

    if not frame.person_boxes:
        return signals

    primary = frame.person_boxes[0]
    entry_dist = _dist_to_entry(primary, frame)

    # D1 — Subject <1m to entry point with dwell
    sensor_close = (frame.distance_m is not None and frame.distance_m < 1.0)
    if (sensor_close or entry_dist < 0.08) and event.dwell_seconds > 5:
        signals.append(ActiveSignal(SIGNALS["D1"], now))

    # D2 — Slow incremental distance reduction
    if len(event.position_history) >= 5:
        if _is_slowly_approaching_entry(event.position_history, frame):
            signals.append(ActiveSignal(SIGNALS["D2"], now))

    # D4 — Camera obstruction posture: subject close to camera, facing it
    # Proxy: bounding box very large (close to camera) + upper-centre position
    camera_proximity = primary.area > 0.3 and primary.cy < 0.4
    if camera_proximity:
        signals.append(ActiveSignal(SIGNALS["D4"], now))

    # D5 — Multi-point perimeter testing (requires cross-frame zone tracking)
    # Placeholder: set upstream by event accumulator when multiple entry zones tested

    return signals


def _contextual_evaluator(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Reads zone history and environmental context.
    Produces F-category signals.
    """
    signals: list[ActiveSignal] = []
    now = time.monotonic()

    # F4 — Physical contact with entry hardware
    # Detected when bounding box overlaps with configured entry hardware region
    # and distance sensor reads <0.3m
    if frame.distance_m is not None and frame.distance_m < 0.3:
        if frame.person_boxes:
            signals.append(ActiveSignal(SIGNALS["F4"], now))

    # F6 — Vehicle: occupant remaining (from vehicle track — passed in via event)

    # E3 — Zone historical recurrence (feeds context multiplier, not additive)
    # Communicated via Context.zone_flagged_24h — no signal weight here

    return signals


# ── Geometry Helpers ──────────────────────────────────────────────────────────

def _dist_to_entry(box: BoundingBox, frame: FrameState) -> float:
    """Euclidean distance from box centre to configured entry point (normalised)."""
    dx = box.cx - frame.entry_x
    dy = box.cy - frame.entry_y
    return math.hypot(dx, dy)


def _velocity(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _is_circling(history: list[tuple[float, float]], threshold: float = 0.05) -> bool:
    """Detects non-linear, looping trajectory."""
    if len(history) < 8:
        return False
    xs = [p[0] for p in history[-8:]]
    ys = [p[1] for p in history[-8:]]
    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    total_travel = sum(_velocity(history[i], history[i+1]) for i in range(len(history)-1))
    direct = _velocity(history[0], history[-1])
    # Circling: lots of travel, little net displacement
    return total_travel > 0 and (direct / total_travel) < 0.3 and x_range > threshold


def _has_scanning_motion(history: list[tuple[float, float]]) -> bool:
    """Detects left-right head scanning from x-axis oscillation in position history."""
    if len(history) < 6:
        return False
    xs = [p[0] for p in history[-6:]]
    direction_changes = sum(
        1 for i in range(1, len(xs)-1)
        if (xs[i] - xs[i-1]) * (xs[i+1] - xs[i]) < 0
    )
    return direction_changes >= 2


def _has_micro_oscillation(history: list[tuple[float, float]]) -> bool:
    """Detects restless micro-movements (weight shifting proxy)."""
    if len(history) < 6:
        return False
    movements = [_velocity(history[i], history[i+1]) for i in range(len(history)-1)]
    avg = sum(movements) / len(movements)
    # High variance in tiny movements = restless stillness
    variance = sum((m - avg) ** 2 for m in movements) / len(movements)
    return avg < 0.01 and variance > 0.000005


def _is_slowly_approaching_entry(
    history: list[tuple[float, float]], frame: FrameState
) -> bool:
    """Returns True if the subject is incrementally reducing distance to entry."""
    if len(history) < 4:
        return False
    dists = [
        math.hypot(p[0] - frame.entry_x, p[1] - frame.entry_y)
        for p in history[-4:]
    ]
    return all(dists[i] > dists[i+1] for i in range(len(dists)-1)) and (dists[0] - dists[-1]) > 0.02


# ── import needed for helpers ─────────────────────────────────────────────────
import math


# ── Composite Extractor ───────────────────────────────────────────────────────

_EVALUATORS: list[Evaluator] = [
    _behavioural_evaluator,
    _object_evaluator,
    _clothing_evaluator,
    _spatial_evaluator,
    _contextual_evaluator,
]


def extract_signals(frame: FrameState, event: EventState) -> list[ActiveSignal]:
    """
    Stage 3 entry point. Runs all evaluators in parallel (conceptually),
    deduplicates by signal ID (latest detection wins), returns combined signal list.

    Budget: ≤100ms per frame.
    """
    all_signals: list[ActiveSignal] = []
    for evaluator in _EVALUATORS:
        all_signals.extend(evaluator(frame, event))

    # Deduplicate: if the same signal ID fires multiple times, keep most recent
    seen: dict[str, ActiveSignal] = {}
    for sig in all_signals:
        sid = sig.signal.id
        if sid not in seen or sig.detected_at > seen[sid].detected_at:
            seen[sid] = sig

    return list(seen.values())


def build_context_from_state(frame: FrameState, event: EventState) -> "Context":
    """Derives the Context multiplier object from frame and event state."""
    from score_engine import Context

    zone_mult = {
        "front": 1.0,
        "side":  1.4,
        "rear":  2.0,
        "roof":  2.5,
    }.get(frame.zone_id, 1.0)

    return Context(
        zone_multiplier            = zone_mult,
        low_visibility             = frame.brightness < 0.4 or frame.contrast < 0.3,
        group_3plus                = event.group_count >= 3,
        zone_flagged_24h           = event.zone_high_events_24h >= 1,
        face_occluded              = frame.brightness < 0.35,
        uniform_matches            = event.uniform_detected and event.uniform_matches_role,
        uniform_mismatches         = event.uniform_detected and not event.uniform_matches_role,
        is_rear_zone               = frame.zone_id == "rear",
        missing_signal_high_stakes = (
            frame.zone_id in ("rear", "roof") and
            frame.brightness < 0.2
        ),
    )