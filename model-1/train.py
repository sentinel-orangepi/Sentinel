import yaml
import os
from ultralytics import YOLO

def main():

    dataset_path = '/content/drive/MyDrive/Sentinel/'
    yaml_path = os.path.join(dataset_path, 'data.yaml')
    
    yaml_data = {
        'path': dataset_path,
        'train': 'crowdhuman_train/Images',  
        'val': 'crowdhuman_val/Images',      
        'nc': 1,                             
        'names': {0: 'person'}               
    }


    print("Writing data.yaml configuration...")
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False)

    print(f"Success! data.yaml created at: {yaml_path}")

    print("Loading the YOLOv8 Nano base model...")
    model = YOLO('yolov8n.pt')

    print("Starting training sequence...")
    results = model.train(
        data=yaml_path,
        epochs=20,
        imgsz=640,
        project='/content/drive/MyDrive/Sentinel/models',
        name='person_detection'
    )
    
    print("Training complete! Best model saved to your Drive.")

if __name__ == '__main__':
    main()