# main.py
import sys
import math
import time
import cv2
from ultralytics import YOLO

from score_engine import ActiveSignal, Context, RiskLevel, SIGNALS, compute_score
from signal_tracker import SignalTracker
from signal_extractor import (
    BoundingBox, FrameState, EventState,
    extract_signals, build_context_from_state,
)
from clothing_classifier import analyser as clothing_analyser
from temporal_signals import evaluate_temporal


# ── Constants ─────────────────────────────────────────────────────────────────

RISK_COLOUR = {
    RiskLevel.LOW:      (34,  197, 94),
    RiskLevel.MEDIUM:   (245, 158, 11),
    RiskLevel.HIGH:     (239, 68,  68),
    RiskLevel.CRITICAL: (220, 38,  38),
}

# Per-category minimum confidence before a signal is admitted to the tracker.
# B-pool is strictest — a false B4 fires a floor=90 alert.
CONF_GATE = {
    "A": 0.45,
    "B": 0.65,
    "C": 0.50,
    "D": 0.45,
    "E": 0.45,
    "F": 0.55,
}

# COCO class → Sentinel signal ID
COCO_SIGNAL_MAP = {
    "backpack":     "B2",
    "suitcase":     "B2",
    "handbag":      "B2",
    "knife":        "B4",
    "scissors":     "B1",
    "baseball bat": "B1",
    "cell phone":   "B9",
}


# ── Render helpers ────────────────────────────────────────────────────────────

def render_score(frame, result, colour):
    """Top-left score and signal list."""
    cv2.putText(frame,
        f"{result.risk_level.value}  {result.s_final:.0f}",
        (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 2)

    sigs = ", ".join(result.active_signals) or "none"
    cv2.putText(frame,
        f"signals: {sigs}",
        (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1)


def render_signal_debug(frame, confirmed, tracker):
    """
    Left panel  — confirmed signals (in scoring pool, green).
    Right panel — pending signals (detected, not yet confirmed, yellow).
    """
    h_frame, w_frame = frame.shape[:2]

    # ── Left: confirmed ───────────────────────────────────────────────────────
    y = 110
    cv2.putText(frame, "CONFIRMED",
        (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)

    for sig in sorted(s.signal.id for s in confirmed):
        y += 16
        desc = SIGNALS[sig].description[:30]
        cv2.putText(frame, f"  v {sig}  {desc}",
            (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 255, 100), 1)

    # ── Right: pending ────────────────────────────────────────────────────────
    y = 110
    cv2.putText(frame, "PENDING",
        (w_frame - 190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 80), 1)

    for sid, ts in sorted(tracker._tracked.items()):
        if not ts.confirmed:
            y += 16
            cv2.putText(frame,
                f"  ... {sid} ({ts.confirm_count}/{ts.CONFIRM_FRAMES})",
                (w_frame - 190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 80), 1)

    return frame


def render_pending_count(frame, tracker, colour):
    pending = tracker.pending_count()
    if pending:
        cv2.putText(frame, f"confirming: {pending}",
            (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)


def render_person_boxes(frame, person_boxes, w, h, colour):
    for bb in person_boxes:
        cv2.rectangle(frame,
            (int(bb.x1 * w), int(bb.y1 * h)),
            (int(bb.x2 * w), int(bb.y2 * h)),
            colour, 2)


def render_all_detections(frame, boxes, names):
    """Debug mode — draw every YOLO detection with label and confidence."""
    for box in boxes:
        label = names[int(box.cls)]
        conf  = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)
        cv2.putText(frame, f"{label} {conf:.2f}",
            (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(source: int | str = 0, zone: str = "front", debug: bool = False):
    model = YOLO("yolo26s.pt")
    cap   = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Source opened — fps={fps:.1f}  zone={zone}  debug={debug}")

    tracker  = SignalTracker()
    event    = EventState(event_id="live-001", zone_id=zone)
    frame_id = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        now  = time.monotonic()

        # ── Stage 2: YOLO detection ───────────────────────────────────────────
        results = model.predict(frame, conf=0.40, verbose=False)
        boxes   = results[0].boxes
        names   = results[0].names

        person_boxes: list[BoundingBox] = []
        object_boxes: list[BoundingBox] = []

        for box in boxes:
            label = names[int(box.cls)]
            conf  = float(box.conf)
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            bb = BoundingBox(x1/w, y1/h, x2/w, y2/h, conf, label)
            if label == "person":
                person_boxes.append(bb)
            else:
                object_boxes.append(bb)

        # ── Stage 3a: clothing analysis ───────────────────────────────────────
        clothing: dict = {}
        if person_boxes:
            primary  = max(person_boxes, key=lambda b: b.confidence)
            clothing = clothing_analyser.analyse(frame, primary, w, h)

        # ── Stage 3b: FrameState and EventState ───────────────────────────────
        brightness = float(frame.mean()) / 255.0

        fs = FrameState(
            frame_id    = frame_id,
            timestamp   = now,
            frame_width = w,
            frame_height= h,
            person_boxes= person_boxes,
            object_boxes= object_boxes,
            zone_id     = zone,
            brightness  = brightness,
        )

        if person_boxes:
            primary = max(person_boxes, key=lambda b: b.confidence)
            event.add_position(primary.cx, primary.cy)
            event.dwell_seconds = event.frame_count / fps

        # ── Stage 3c: signal collection ───────────────────────────────────────
        detected_ids: set[str] = set()

        # 1. Behavioural / spatial from extractor
        raw_signals = extract_signals(fs, event)
        detected_ids.update(s.signal.id for s in raw_signals)

        # 2. Temporal / geometric — pure position math, no model needed
        if person_boxes and len(event.position_history) >= 2:
            temporal = evaluate_temporal(
                position_history = event.position_history,
                dwell_seconds    = event.dwell_seconds,
                frame_width      = w,
                frame_height     = h,
                entry_x          = fs.entry_x,
                entry_y          = fs.entry_y,
            )
            detected_ids.update(temporal)

        # 3. COCO object detections
        for bb in object_boxes:
            sid = COCO_SIGNAL_MAP.get(bb.label)
            if sid and sid in SIGNALS:
                cat = SIGNALS[sid].id[0]
                if bb.confidence >= CONF_GATE.get(cat, 0.45):
                    detected_ids.add(sid)

        # 4. Group detection
        if len(person_boxes) >= 2:
            detected_ids.add("A12")

        # 5. Clothing signals
        if clothing.get("face_occluded"):   detected_ids.add("C1")
        if clothing.get("all_dark"):        detected_ids.add("C3")
        if clothing.get("heavy_clothing"):  detected_ids.add("C2")

        # ── Stage 3d: tracker — single state machine ──────────────────────────
        tracker.update(detected_ids)
        confirmed = tracker.confirmed_signals()

        # ── Stage 4: score ────────────────────────────────────────────────────
        ctx = build_context_from_state(fs, event)
        ctx.face_occluded = clothing.get("face_occluded", False)

        result = compute_score(confirmed, ctx)
        colour = RISK_COLOUR[result.risk_level]

        # ── Render ────────────────────────────────────────────────────────────
        if debug:
            render_all_detections(frame, boxes, names)

        render_person_boxes(frame, person_boxes, w, h, colour)
        render_score(frame, result, colour)
        render_pending_count(frame, tracker, colour)
        render_signal_debug(frame, confirmed, tracker)  

        # ── Alert ─────────────────────────────────────────────────────────────
        if result.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            print(
                f"[{result.risk_level.value}] "
                f"frame={frame_id:05d}  "
                f"score={result.s_final:.1f}  "
                f"signals={list(result.active_signals)}"
            )
            if result.overrides_triggered:
                print(f"  overrides: {list(result.overrides_triggered)}")

        if debug:
            print(f"\n── frame {frame_id:05d} ──")
            print(tracker.debug_state())
            print(result.explain())

        cv2.imshow("Sentinel", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_id          += 1
        event.frame_count += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    source = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    zone   = sys.argv[2] if len(sys.argv) > 2 else "front"
    debug  = "--debug" in sys.argv
    run(source, zone, debug)