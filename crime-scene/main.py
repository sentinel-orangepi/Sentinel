"""
main.py — Entry point.

Threading model (macOS-compatible):
  Worker thread  — full inference pipeline + scene update + render.
                   Deposits annotated frames into display_queue.
  Main thread    — drains display_queue and calls cv2.imshow.
                   Owns all GUI calls (Cocoa requirement on macOS).

If no preview is requested, no queue or thread is created —
the pipeline runs entirely on the main thread.
"""

from __future__ import annotations
import argparse
import json
import queue
import threading

import cv2

from pipeline import PersonStage, ObjectStage, AssociationStage, PoseStage
from scene import Scene
from scene_evaluator import SceneUpdater, SceneEvaluator
from actions import ConsoleAlertAction, LivePreviewAction, SaveFrameAction


def run(
    video_path: str = "./weapon_knife.mp4",
    person_model_path: str = "./person-intelligence.pt",
    object_model_path: str = "./object-intelligence.pt",
    pose_model_path: str = "./pose.pt",
    object_conf: float = 0.35,
    iou_threshold: float = 0.45,
    overlap_threshold: float = 0.30,
    output_dir: str = "./saved_frames",
    live_preview: bool = True,
    save_threat_only: bool = True,
) -> None:

    # ── Pipeline stages ───────────────────────────────────────────────────────
    person_stage = PersonStage(person_model_path, iou_threshold)
    pose_stage = PoseStage(pose_model_path)
    object_stage = ObjectStage(object_model_path, object_conf)
    association_stage = AssociationStage(overlap_threshold)

    # ── Scene graph ───────────────────────────────────────────────────────────
    scene = Scene()
    updater = SceneUpdater()
    evaluator = SceneEvaluator()

    # ── Actions ───────────────────────────────────────────────────────────────
    actions = [
        ConsoleAlertAction(),
        SaveFrameAction(output_dir, save_all=not save_threat_only),
    ]

    # Bounded queue — inference deposits frames, main thread displays them.
    # maxsize=2 means inference is never more than 2 frames ahead of display.
    # Frames are dropped (not buffered) when the queue is full.
    display_queue: queue.Queue = queue.Queue(maxsize=2)
    preview: LivePreviewAction | None = None

    if live_preview:
        preview = LivePreviewAction(display_queue)
        actions.append(preview)

    # ── Inference worker ──────────────────────────────────────────────────────
    stop_event = threading.Event()

    def inference_worker() -> None:
        try:
            for frame_idx, frame, persons in person_stage.stream(video_path):
                if stop_event.is_set():
                    break
                
                pose_stage.estimate(frame, persons)

                detections = object_stage.detect(frame, persons)
                association_stage.associate(detections, persons)
                intel = association_stage.assess_threat(
                    detections, frame_idx, frame, persons
                )

                updater.update(scene, intel)
                alerts = evaluator.evaluate(scene)

                for action in actions:
                    action(scene, intel, alerts)

        finally:
            # Sentinel value signals the main thread's display loop to exit
            display_queue.put(None)

    worker = threading.Thread(target=inference_worker, daemon=True, name="inference")
    worker.start()

    # ── Main thread: display loop (macOS requires imshow on main thread) ──────
    window = "Sentinel"
    if live_preview:
        print(f"Sentinel active — source: '{video_path}'  |  press 'q' to stop")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        while True:
            try:
                frame = display_queue.get(timeout=1.0)
            except queue.Empty:
                # Inference thread may still be starting up — keep waiting
                if not worker.is_alive():
                    break
                continue

            if frame is None:
                # Sentinel received — inference is done
                break

            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                if preview:
                    preview.stop = True
                break

        cv2.destroyAllWindows()
    else:
        print(f"Sentinel active — source: '{video_path}'  (headless)")

    worker.join()

    # ── Final report ──────────────────────────────────────────────────────────
    print("\nFinal scene summary:")
    print(json.dumps(scene.summary(), indent=2))
    print("Processing complete.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sentinel CCTV Intelligence")
    p.add_argument("--video", default="./weapon_knife.mp4")
    p.add_argument("--person-model", default="./person-intelligence.pt")
    p.add_argument("--object-model", default="./object-intelligence.pt")
    p.add_argument("--object-conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--overlap", type=float, default=0.30)
    p.add_argument("--output-dir", default="./saved_frames")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--save-all", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        video_path=args.video,
        person_model_path=args.person_model,
        object_model_path=args.object_model,
        object_conf=args.object_conf,
        iou_threshold=args.iou,
        overlap_threshold=args.overlap,
        output_dir=args.output_dir,
        live_preview=not args.no_preview,
        save_threat_only=not args.save_all,
    )
