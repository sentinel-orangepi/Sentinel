"""
actions.py — Response layer.

macOS/Cocoa constraint: cv2.imshow must be called from the main thread.
LivePreviewAction therefore does NOT own a display loop — it only renders
the frame and deposits it into a queue. The main thread consumes that queue.

See main.py for the display loop.
"""
from __future__ import annotations
import os
import queue
import time
from typing import Protocol

import cv2
import numpy as np

from domain          import BBox, ThreatLevel, FrameIntelligence
from scene           import Scene, ScenePerson
from scene_evaluator import THREAT_CLASSES


# ─── Action Protocol ──────────────────────────────────────────────────────────

class Action(Protocol):
    def __call__(self, scene: Scene, intel: FrameIntelligence, alerts: list[str]) -> None: ...


# ─── Color Palette ────────────────────────────────────────────────────────────

_LEVEL_COLOR: dict[ThreatLevel, tuple[int, int, int]] = {
    ThreatLevel.CLEAR:    (160, 160, 160),
    ThreatLevel.ADVISORY: (  0, 200, 255),
    ThreatLevel.WARNING:  (  0, 130, 255),
    ThreatLevel.CRITICAL: (  0,   0, 210),
}
_PERSON_CLEAR = (80, 210, 80)
_FONT         = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE   = 0.52
_THICKNESS    = 2


# ─── Drawing Primitives ───────────────────────────────────────────────────────

def _draw_box(frame: np.ndarray, bbox: BBox, label: str, color: tuple) -> None:
    cv2.rectangle(frame, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), color, _THICKNESS)
    (tw, th), bl = cv2.getTextSize(label, _FONT, _FONT_SCALE, 1)
    tag_y = max(bbox.y1 - 4, th + 4)
    cv2.rectangle(frame, (bbox.x1, tag_y - th - bl), (bbox.x1 + tw + 6, tag_y + bl), color, cv2.FILLED)
    cv2.putText(frame, label, (bbox.x1 + 3, tag_y - bl // 2), _FONT, _FONT_SCALE, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_threat_bar(frame: np.ndarray, person: ScenePerson, color: tuple) -> None:
    bw, x  = 5, person.bbox.x2 + 3
    h      = person.bbox.height
    filled = int(h * person.threat_score)
    cv2.rectangle(frame, (x, person.bbox.y1), (x + bw, person.bbox.y2), (50, 50, 50), cv2.FILLED)
    if filled > 0:
        cv2.rectangle(frame, (x, person.bbox.y2 - filled), (x + bw, person.bbox.y2), color, cv2.FILLED)


def _draw_head(frame: np.ndarray, person: ScenePerson) -> None:
    if person.head is None:
        return
    b = person.head.bbox
    cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), (200, 200, 255), 1)


def _draw_hud(frame: np.ndarray, scene: Scene, alerts: list[str], fps: float) -> None:
    color = _LEVEL_COLOR[scene.threat_level]
    h, w  = frame.shape[:2]

    for i, line in enumerate([
        f"Frame  {scene.current_frame:06d}",
        f"Threat {scene.threat_level.name}",
        f"Persons {len(scene.persons)}",
    ]):
        cv2.putText(frame, line, (10, 22 + i * 20), _FONT, _FONT_SCALE, color, _THICKNESS, cv2.LINE_AA)

    cv2.putText(frame, f"FPS {fps:.1f}", (w - 90, 22), _FONT, _FONT_SCALE, (180, 255, 180), _THICKNESS, cv2.LINE_AA)

    for j, alert in enumerate(reversed(alerts[-5:])):
        cv2.putText(frame, alert, (10, h - 12 - j * 18), _FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


# ─── Renderer (thread-safe — pure numpy, no GUI calls) ────────────────────────

def render(scene: Scene, intel: FrameIntelligence, alerts: list[str], fps: float = 0.0) -> np.ndarray:
    """Produces an annotated frame. Safe to call from any thread."""
    frame = intel.frame.copy()

    for person in scene.persons.values():
        color  = _PERSON_CLEAR if person.threat_level == ThreatLevel.CLEAR else _LEVEL_COLOR[person.threat_level]
        motion = "◼" if person.is_stationary else "▶"
        _draw_box(frame, person.bbox, f"P#{person.track_id} {person.confidence:.2f} {motion}", color)
        _draw_threat_bar(frame, person, color)
        _draw_head(frame, person)

        for obj in person.held_objects.values():
            obj_color = _LEVEL_COLOR.get(
                THREAT_CLASSES.get(obj.object_class.lower(), ThreatLevel.ADVISORY),
                _LEVEL_COLOR[ThreatLevel.ADVISORY],
            )
            _draw_box(frame, obj.bbox, f"{obj.object_class} {obj.frames_held}f {obj.confidence:.2f}", obj_color)

    for obj in scene.unattributed_objects:
        _draw_box(frame, obj.bbox, f"{obj.object_class} ? {obj.confidence:.2f}", _LEVEL_COLOR[ThreatLevel.ADVISORY])

    _draw_hud(frame, scene, alerts, fps)
    return frame


# ─── Built-in Actions ─────────────────────────────────────────────────────────

class SaveFrameAction:
    def __init__(self, output_dir: str, save_all: bool = False) -> None:
        self._output_dir = output_dir
        self._save_all   = save_all
        os.makedirs(output_dir, exist_ok=True)

    def __call__(self, scene: Scene, intel: FrameIntelligence, alerts: list[str]) -> None:
        if not self._save_all and scene.threat_level == ThreatLevel.CLEAR:
            return
        path = os.path.join(self._output_dir, f"frame_{intel.frame_idx:06d}.jpg")
        cv2.imwrite(path, render(scene, intel, alerts))


class ConsoleAlertAction:
    def __call__(self, scene: Scene, intel: FrameIntelligence, alerts: list[str]) -> None:
        if not alerts:
            return
        print(f"\n▸ Frame {intel.frame_idx:06d}  [{scene.threat_level.name}]")
        for alert in alerts:
            print(f"  {alert}")
        for event in [e for e in scene.recent_events(5) if e.frame_idx == intel.frame_idx]:
            print(f"  ◎ {event.event_type}: {event.description}")


class LivePreviewAction:
    """
    Renders frames and deposits them into a shared queue.
    cv2.imshow is NOT called here — the main thread owns that (macOS requirement).
    Pass `display_queue` from main.py; the main loop drains it.
    """

    def __init__(self, display_queue: "queue.Queue[np.ndarray | None]") -> None:
        self._queue   = display_queue
        self.stop     = False
        self._last_ts = time.monotonic()
        self._fps     = 0.0

    def __call__(self, scene: Scene, intel: FrameIntelligence, alerts: list[str]) -> None:
        now           = time.monotonic()
        self._fps     = 1.0 / max(now - self._last_ts, 1e-6)
        self._last_ts = now

        annotated = render(scene, intel, alerts, fps=self._fps)

        try:
            self._queue.put_nowait(annotated)
        except queue.Full:
            pass   # display is behind — drop frame, inference keeps running