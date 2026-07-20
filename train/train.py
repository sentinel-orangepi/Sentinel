# train.py
from ultralytics import YOLO

model = YOLO("yolo26s.pt")  

results = model.train(
    data      = "dataset/data.yaml",
    epochs    = 50,
    imgsz     = 640,
    batch     = 8,           # reduce to 4 if you get memory errors on M-series
    patience  = 10,          # stop early if val loss plateaus
    lr0       = 0.001,       # lower than default — you're fine-tuning not training
    freeze    = 10,          # freeze first 10 layers, only tune head
    project   = "sentinel",
    name      = "threat-v1",
    device    = "mps",       # Apple Silicon GPU — remove this line on non-Mac
)

print(f"Best weights: {results.save_dir}/weights/best.pt")