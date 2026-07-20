import os
import cv2
import time
from ultralytics import YOLO

from mean_box import fuse_detections, draw_fused



# 1. Define paths inside your Google Drive workspace
VIDEO_SOURCE = "./weapon_knife.mp4"
ALERT_DIR = "./detected_alerts"

# Ensure the directory exists
os.makedirs(ALERT_DIR, exist_ok=True)

# model = YOLO("yolo26n.pt") 
MODEL_PATH = "./best.pt" 
model = YOLO(MODEL_PATH) 

def run(model_path: str = "./best.pt", iou_threshold: float = 0.45) -> None:
    """
    Streams with fused bounding boxes, logs detections, 
    and saves raw & custom-annotated frames.
    """
    model = YOLO(model_path)
    
    # 1. Stream with high resolution and very low confidence
    stream = model.predict(
        source=VIDEO_SOURCE, 
        device="mps",      # Remove or change if you aren't on a Mac/Apple Silicon
        stream=True, 
        conf=0.10, 
        imgsz=1280, 
        show=False, 
        verbose=False
    )

    print("Weighted Box Fusion active — press 'q' to quit.")

    frame_count = 0
    for result in stream:
        frame_count += 1
        
        # 2. Get custom fused detections
        detections = fuse_detections(result, iou_threshold)
        
        # 3. Check if *any* object was detected in this frame
        if len(result.boxes) > 0:
            
            # Gather a list of everything detected in this frame for the print log
            detected_items = []
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])
                detected_items.append(f"{class_name} ({confidence:.2f})")
                
            print(f"Frame {frame_count} 👁️ Saw: {', '.join(detected_items)}")

            # 4. Save both versions of the frame
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            
            # --- SAVE RAW FRAME ---
            raw_filename = f"RAW_{timestamp}_frame{frame_count}.jpg"
            raw_path = os.path.join(ALERT_DIR, raw_filename)
            cv2.imwrite(raw_path, result.orig_img)
            
            # --- SAVE CUSTOM ANNOTATED FRAME ---
            # Make a clean copy for the custom annotations
            annotated_frame = result.orig_img.copy() 
            # Apply your custom drawing logic instead of result.plot()
            draw_fused(annotated_frame, detections) 
            
            ann_filename = f"ANNOTATED_{timestamp}_frame{frame_count}.jpg"
            ann_path = os.path.join(ALERT_DIR, ann_filename)
            cv2.imwrite(ann_path, annotated_frame)

        # 5. Live Display Window (Optional, keeping it from your first snippet)
        display_frame = result.orig_img.copy()
        draw_fused(display_frame, detections)
        cv2.imshow("Fused Detections", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    print("Diagnostics complete! Check your Drive folder for the side-by-side images.")

if __name__ == "__main__":
    run()