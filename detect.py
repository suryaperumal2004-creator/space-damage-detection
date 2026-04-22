from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train6/weights/best.pt")

# Run detection on image
results = model.predict(
    source="test.jpg",  # change to your image
    conf=0.25,
    save=True
)

print("Detection completed")