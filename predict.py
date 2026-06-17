import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("final_emotion_model.keras")

# Emotion labels
emotions = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Read image
img = cv2.imread("D:\Facial-recc\image_girl.jpg", 0)

if img is None:
    print("Image not found!")
    exit()

# Preprocess
img = cv2.resize(img, (48, 48))
img = img / 255.0

img = np.reshape(img, (1, 48, 48, 1))

# Predict
prediction = model.predict(img)

emotion = emotions[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("Emotion:", emotion)
print(f"Confidence: {confidence:.2f}%")