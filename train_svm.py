import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib


# ==============================
# CHANGE THIS PATH TO YOUR DATASET
# ==============================
dataset_path = r"D:/Sachin/Project/Prodigy/Cats vs Dogs classification/archive/dataset"


# ==============================
# LOAD IMAGES (FAST VERSION)
# ==============================
def load_images(folder, max_per_class=300):

    images = []
    labels = []

    for label, animal in enumerate(["cats", "dogs"]):

        path = os.path.join(folder, animal)

        files = os.listdir(path)[:2000]  # LIMIT DATA

        for file in files:

            img_path = os.path.join(path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            # Smaller size = faster training
            img = cv2.resize(img, (64, 64))

            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            img = img.flatten()

            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels)


print("Loading training data...")

X_train, y_train = load_images(os.path.join(dataset_path, "train"))
X_val, y_val = load_images(os.path.join(dataset_path, "validation"))

print("Training samples:", X_train.shape[0])


# ==============================
# FEATURE SCALING
# ==============================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# ==============================
# TRAIN SVM MODEL
# ==============================
print("Training SVM model...")

model = SVC(kernel='linear')

model.fit(X_train, y_train)

print("Training completed!")


# ==============================
# VALIDATION ACCURACY
# ==============================
val_pred = model.predict(X_val)
accuracy = accuracy_score(y_val, val_pred)

print("Validation Accuracy:", round(accuracy * 100, 2), "%")


# ==============================
# SAVE MODEL + SCALER
# ==============================
joblib.dump(model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved as svm_model.pkl")
print("Scaler saved as scaler.pkl")
