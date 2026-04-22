import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# =========================
# LOAD FEATURES
# =========================
X = np.load("X_features.npy")
y = np.load("y_labels.npy")

print("✅ Features loaded")
print(f"📐 X shape: {X.shape}")
print(f"🏷️ y shape: {y.shape}")

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"📊 Training samples: {len(X_train)}")
print(f"📊 Testing samples: {len(X_test)}")

# =========================
# TRAIN SVM MODEL
# =========================
model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)
print("🚀 Model training completed")

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

print("🧩 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "space_component_svm.pkl")
print("\n💾 Model saved as space_component_svm.pkl")
