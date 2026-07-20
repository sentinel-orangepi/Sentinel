import cv2
from ultralytics import YOLO

# 1. Load your model
model_path = './object-intellegence.pt'
model = YOLO(model_path)

# 2. Open the video file
video_path = './weapon-2.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file {video_path}")
    exit()

print("🎥 Running debug mode... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video stream.")
        break  

    # FIX 1 & 2: Removed stream=True, dropped conf down to 0.05 to reveal low-conf predictions
    # We also pass imgsz=640 explicitly to match training
    results = model.predict(source=frame, conf=0.05, imgsz=640, verbose=False)

    # Grab the first result object from the list
    r = results[0]
    
    # Debug print: Let's see if it's finding ANY boxes at all in the terminal
    if len(r.boxes) > 0:
        print(f"Detected {len(r.boxes)} item(s) in this frame! Confs: {r.boxes.conf.tolist()}")

    # Draw the boxes
    annotated_frame = r.plot()
    cv2.imshow("YOLO Detection Playback (Debug Mode)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Playback stopped by user.")
        break

cap.release()
cv2.destroyAllWindows()