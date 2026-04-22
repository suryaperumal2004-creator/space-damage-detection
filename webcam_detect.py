import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train6/weights/best.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run detection
    results = model.predict(
        frame,
        conf=0.25,
        verbose=False
    )

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Show result
    cv2.imshow(
        "Space Damage Detection System",
        annotated_frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()