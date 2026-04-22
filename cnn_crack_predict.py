import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# ✅ Load trained crack model (CORRECT NAME)
model = tf.keras.models.load_model("crack_detection_model.keras")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Non-Crack", "Crack"]

# ✅ Folder containing test images
test_dir = "test_images_crack"

# Safety check
if not os.path.exists(test_dir):
    raise FileNotFoundError(f"Folder '{test_dir}' not found")

for img_name in os.listdir(test_dir):
    img_path = os.path.join(test_dir, img_name)

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = int(prediction[0][0] > 0.5)  # Binary classification
    confidence = prediction[0][0] * 100 if class_index == 1 else (1 - prediction[0][0]) * 100

    print(f"🖼 Image: {img_name}")
    print(f"🔍 Prediction: {CLASS_NAMES[class_index]}")
    print(f"📊 Confidence: {confidence:.2f}%")
    print("-" * 40)
