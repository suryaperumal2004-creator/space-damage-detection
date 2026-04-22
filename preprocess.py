import os
import cv2
import numpy as np
from skimage.feature import hog

# =========================
# CONFIGURATION
# =========================
DATASET_DIR = "dataset"
PROCESSED_DIR = "processed_dataset"
IMAGE_SIZE = (128, 128)

CATEGORIES = {
    "solar_panel": 0,
    "antenna": 1,
    "thermal_blanket": 2
}

os.makedirs(PROCESSED_DIR, exist_ok=True)

X_features = []
y_labels = []

# =========================
# PROCESS DATASET
# =========================
for category, label in CATEGORIES.items():
    folder_path = os.path.join(DATASET_DIR, category)

    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        continue

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        # Read image
        img = cv2.imread(file_path)

        if img is None:
            print(f"⚠️ Skipped unreadable image: {file_path}")
            continue

        # Resize
        img = cv2.resize(img, IMAGE_SIZE)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # HOG feature extraction
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8,8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        X_features.append(hog_features)
        y_labels.append(label)

# =========================
# SAVE FEATURES
# =========================
X_features = np.array(X_features)
y_labels = np.array(y_labels)

np.save("X_features.npy", X_features)
np.save("y_labels.npy", y_labels)

print("✅ TASK–3 PREPROCESSING COMPLETED SUCCESSFULLY")
print(f"📐 Feature shape: {X_features.shape}")
print(f"🏷️ Labels shape: {y_labels.shape}")
