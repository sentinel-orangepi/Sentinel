import os
import cv2
import time
from ultralytics import YOLO

# 1. Paths (Ensure the video is in your current working directory)
VIDEO_SOURCE = "evaluation.mp4" 
ALERT_DIR = "./final_detected_alerts"

os.makedirs(ALERT_DIR, exist_ok=True)

# 2. LOAD YOUR BRAND NEW MODEL
# Using the exact path generated from your training logs
MODEL_PATH = "./runs/detect/train/weights/best.pt" 
model = YOLO(MODEL_PATH) 

print("Starting Custom CCTV Weapon Detection Stream...")

# 3. Stream the video
results = model.predict(source=VIDEO_SOURCE, device=0, stream=True, conf=0.25, imgsz=640)

frame_count = 0
for result in results:
    frame_count += 1
    
    if len(result.boxes) > 0:
        has_weapon = False
        
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            
            # We explicitly target the 'weapon' class based on your training logs
            if class_name in ["weapon", "knife", "gun"]:
                has_weapon = True
                print(f"🚨 THREAT DETECTED: {class_name} at frame {frame_count} ({confidence:.2f} conf)")

        # Save the frame only if a weapon was spotted
        if has_weapon:
            timestamp = time.strftime("%H%M%S")
            output_filename = f"THREAT_frame{frame_count}.jpg"
            output_path = os.path.join(ALERT_DIR, output_filename)
            
            annotated_frame = result.plot()
            cv2.imwrite(output_path, annotated_frame)

print(f"Stream complete! Check the '{ALERT_DIR}' folder for evidence.")