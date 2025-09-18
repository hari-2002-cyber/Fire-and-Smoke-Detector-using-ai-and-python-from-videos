import cv2
from ultralytics import YOLO
import os

def main():
    # ✅ Set paths
    weights = "D:/fire_smoke_detector/runs/detect/train10/weights/best.pt"
    source = "D:/fire_smoke_detector/uploads/test_video3.mp4"
    output_dir = "D:/fire_smoke_detector/outputs"

    # Load YOLO model
    model = YOLO(weights)

    # Ensure output folder exists
    os.makedirs(output_dir, exist_ok=True)

    # Open video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Error: Could not open source {source}")
        return

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO detection
        results = model(frame)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Init writer with same size as input video
        if out is None:
            h, w = annotated_frame.shape[:2]
            out = cv2.VideoWriter(os.path.join(output_dir, "result.mp4"), fourcc, 20, (w, h))

        out.write(annotated_frame)

    cap.release()
    if out:
        out.release()

    print(f"✅ Detection finished! Video saved at {output_dir}/result.mp4")

if __name__ == "__main__":
    main()
