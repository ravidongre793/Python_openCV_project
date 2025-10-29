import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# =========================================
# Load YOLO
# =========================================
yolo_model = YOLO("yolov8n.pt")

# =========================================
# Load Haar cascades
# =========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# =========================================
# Load emotion/fatigue model
# This should be a model trained to classify:
# ["Neutral", "Happy", "Sad", "Fatigue"]
# =========================================
emotion_model = load_model("train_emotion_model.py")  # replace with your trained model
emotion_classes = ["Neutral", "Happy", "Sad", "Fatigue"]

# =========================================
# Open webcam
# =========================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------------
    # YOLO object detection
    # -----------------------------
    results = yolo_model(frame)
    annotated_frame = results[0].plot()

    # -----------------------------
    # Face detection
    # -----------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, (64,64)) / 255.0
        face_input = np.expand_dims(face_resized, axis=0)
        face_input = np.expand_dims(face_input, axis=-1)  # grayscale channel

        # Predict emotion/fatigue
        pred = emotion_model.predict(face_input)
        emotion_idx = np.argmax(pred)
        emotion_label = emotion_classes[emotion_idx]

        # Draw rectangle and label
        cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(annotated_frame, emotion_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

    # -----------------------------
    # Show frame
    # -----------------------------
    cv2.imshow("YOLO + Emotion/Fatigue Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
