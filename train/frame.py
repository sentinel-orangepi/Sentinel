from __future__ import annotations

import cv2
from ultralytics import YOLO
from mean_box import fuse_detections, draw_fused



# ── Entry Point ────────────────────────────────────────────────────────────────

def run(model_path: str = "./best.pt", iou_threshold: float = 0.45) -> None:
    """
    Drop-in replacement for the original predict loop.
    Streams from the default webcam with fused bounding boxes.
    """
    model  = YOLO(model_path)
    stream = model.predict(source="0", stream=True, show=False, verbose=False)

    print("Weighted Box Fusion active — press 'q' to quit.")

    for result in stream:
        frame      = result.orig_img.copy()
        detections = fuse_detections(result, iou_threshold)
        draw_fused(frame, detections)

        cv2.imshow("Fused Detections", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()