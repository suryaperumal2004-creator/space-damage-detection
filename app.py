import streamlit as st
import cv2
import numpy as np
import os
from ultralytics import YOLO

st.title("Space Damage Detection System")

MODEL_PATH = "runs/detect/train7/weights/best.pt"

# Stronger thresholds to reduce false damage detection
CONF_THRESHOLD = 0.45
DISPLAY_THRESHOLD = 0.55

# Minimum box size filter (prevents tiny false detections)
MIN_BOX_AREA = 500

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")

else:
    model = YOLO(MODEL_PATH)

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.read()

        image = cv2.imdecode(
            np.frombuffer(file_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        results = model.predict(
            image,
            conf=CONF_THRESHOLD,
            iou=0.5
        )

        annotated = results[0].plot()

        boxes = results[0].boxes

        valid_detection = False

        if boxes is not None and len(boxes) > 0:

            for box in boxes:

                conf = float(box.conf[0])
                cls = int(box.cls[0])

                label = model.names[cls]

                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0]

                width = x2 - x1
                height = y2 - y1

                area = width * height

                # Apply strict filtering
                if conf >= DISPLAY_THRESHOLD and area >= MIN_BOX_AREA:

                    valid_detection = True

                    st.success(
                        f"Detected: {label} | Confidence: {conf:.2f}"
                    )

        if not valid_detection:

            st.info("No Damage Detected")

        st.image(
            annotated,
            caption="Detection Result",
            use_container_width=True
        )