# train_yolo.py

print("Starting YOLO training...")

from ultralytics import YOLO

def main():
    print("Loading YOLO model...")

    # Load pretrained YOLOv8 model
    model = YOLO("yolov8s.pt")

    print("Model loaded successfully.")
    print("Training started...")

    # Train the model using your dataset
    model.train(
        data="dataset/data.yaml",  # path to your dataset yaml
        epochs=100,                # number of training cycles
        imgsz=640,                 # image size
        batch=8,                   # batch size
        patience=20,               # early stopping
        augment=True               # data augmentation
    )

    print("Training completed.")

# This ensures the script runs properly
if __name__ == "__main__":
    main()
    