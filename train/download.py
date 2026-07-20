from roboflow import Roboflow

# Initialize Roboflow with your private API key
rf = Roboflow(api_key="I7Y55KM8ErxvBFQTkZ5K")

# Point to the specific project and version you want to use
workspace = rf.workspace("weapon-detection-cctv")
project = workspace.project("weapon-detection-cctv-v3-dataset")
dataset = project.version(1).download("yolov8")


print(f"Dataset downloaded to: {dataset.location}")