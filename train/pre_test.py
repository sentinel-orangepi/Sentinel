
import os
import cv2
import time
from ultralytics import YOLO

# 1. Define paths inside your Google Drive workspace
VIDEO_SOURCE = "weapon_knife.mp4"
ALERT_DIR = "./detected_alerts"


model = YOLO("yolo26n.pt") 

print("Starting Weapon Detection Stream...")

# 3. Stream through the video frame-by-frame
# stream=True optimizes memory usage for videos
results = model.predict(source=VIDEO_SOURCE, device=0, stream=True, conf=0.10,imgsz=1280)

frame_count = 0
for result in results:
    frame_count += 1
    
    # Check if any objects were detected in this specific frame
    if len(result.boxes) > 0:
        has_weapon = False
        
        # Loop through each bounding box detected in the frame
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            
            # --- DETECTION FILTER ---
            # Pretrained COCO closest weapon matches: 'knife' (class 43) or 'scissors' (class 76)
            # NOTE: When you fine-tune your Roboflow weapon dataset later, 
            # change this condition to match your custom class (e.g., class_name == "gun")
            if class_name in ["knife", "scissors","weapons"] or class_id == 43:
                has_weapon = True
                print(f"🚨 ALERT: {class_name} detected at frame {frame_count} ({confidence:.2f} conf)")

        # 4. If a weapon was seen, save the annotated frame to Google Drive
        if has_weapon:
            # Generate a unique filename using timestamp and frame index
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            output_filename = f"alert_{timestamp}_frame{frame_count}.jpg"
            output_path = os.path.join(ALERT_DIR, output_filename)
            
            # Get the frame image with bounding boxes drawn on it
            annotated_frame = result.plot()
            
            # Save directly to the Drive alerts folder
            cv2.imwrite(output_path, annotated_frame)
            print(f"💾 Captured frame saved to: {output_path}")

