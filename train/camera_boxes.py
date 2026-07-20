from ultralytics import YOLO

# 1. Load the YOLO26 model
model = YOLO("./best.pt")

# 2. Run the predictor with a loop to keep it alive
# We use source="0" for the default Mac webcam
results = model.predict(source="0", show=True, stream=True)

print("Stream started! Click on the video window and press 'q' to quit.")

# 3. CRITICAL: You must iterate through the stream generator 
# to keep the video window open and updating!
for result in results:
    pass  # This keeps the stream looping frame-by-frame