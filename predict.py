import cv2
import joblib
import numpy as np
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Error: Image not found")
        return
    img = cv2.resize(img, (64, 64))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.flatten().reshape(1, -1)
    img = scaler.transform(img)
    pred = model.predict(img)
    print("\nPrediction for:", image_path)
    if pred == 0:
        print("Result: CAT ...")
    else:
        print("Result: DOG ...")
image_path = input("Enter image path: ")

predict_image(image_path)
