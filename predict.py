import cv2
import numpy as np
import joblib
from skimage.feature import hog

# =========================
# CONFIG
# =========================
IMAGE_SIZE = (128, 128)

LABELS = {
    0: "Satellite Solar Panel",
    1: "Satellite Antenna",
    2: "Thermal Blanket"
}

# =========================
# LOAD MODEL
# =========================
model = joblib.load("space_component_svm.pkl")
print("✅ Model loaded successfully")

# =========================
# LOAD TEST IMAGE
# =========================
image_path = "test_images/test1.jpg"
image_path = "test_images/test2.jpg"
image_path = "test_images/test3.jpg"
img = cv2.imread(image_path)
if img is None:
    raise ValueError("❌ Image not found or unreadable")

img = cv2.resize(img, IMAGE_SIZE)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# =========================
# EXTRACT HOG FEATURES
# =========================
hog_features = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)

hog_features = hog_features.reshape(1, -1)

# =========================
# PREDICTION
# =========================
prediction = model.predict(hog_features)[0]
confidence = model.decision_function(hog_features)

print("\n🔍 Prediction Result")
print("🛰️ Predicted Component:", LABELS[prediction])
print("📊 Confidence Scores:", confidence)
