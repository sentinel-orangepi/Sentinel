from __future__ import annotations

import os
import cv2
from ultralytics import YOLO

from tracker import BBoxSmoother, build_person_tracks, draw_tracks


def run(
    video_path:     str   = "./weapon_knife.mp4",
    model_path:     str   = "./person-intelligence.pt",
    iou_threshold:  float = 0.45,
    position_alpha: float = 0.70,
    size_alpha:     float = 0.85,
    output_dir:     str   = "./saved_frames",
) -> None:
    model    = YOLO(model_path)
    smoother = BBoxSmoother(position_alpha, size_alpha)
    
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    stream = model.track(
        source=video_path,
        stream=True,
        persist=True,
        show=False,
        verbose=False,
    )

    print(f"Person Intelligence active — processing and saving frames to '{output_dir}'...")

    for frame_idx, result in enumerate(stream):
        frame   = result.orig_img.copy()
        persons = build_person_tracks(result, iou_threshold) 
        persons = smoother.smooth(persons)                     
        draw_tracks(frame, persons)

        # Construct the file path and save the frame
        save_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(save_path, frame)

    print("Processing complete.")


if __name__ == "__main__":
    run()
    