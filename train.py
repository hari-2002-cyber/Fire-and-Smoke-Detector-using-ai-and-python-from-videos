from ultralytics import YOLO

def main():
    # Load YOLOv8n model
    model = YOLO("yolov8n.pt")
    
    # Train the model
    model.train(
        data="D:/fire_smoke_detector/data/fire_smoke.yaml",  
        epochs=50,
        imgsz=640,
        batch=16
    )

if __name__ == "__main__":
    main()

