import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ---------------------------
# Load FER-2013 CSV
# ---------------------------
data = pd.read_csv("fer2013.csv")  # replace with path to dataset
pixels = data['pixels'].tolist()
faces = []
for pixel_seq in pixels:
    face = [int(p) for p in pixel_seq.split()]
    face = np.asarray(face).reshape(48,48)
    faces.append(face.astype('float32')/255.0)
faces = np.asarray(faces)
faces = np.expand_dims(faces, -1)  # grayscale channel

# Labels (select only subset or map to your classes)
# Example: 0=Neutral, 3=Happy, 4=Sad, 6=Fatigue (if you have images)
labels = to_categorical(data['emotion'], num_classes=7)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(faces, labels, test_size=0.2, random_state=42)

# ---------------------------
# Build CNN
# ---------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')  # number of emotion classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------------------------
# Train model
# ---------------------------
history = model.fit(X_train, y_train, epochs=20, batch_size=64, validation_split=0.2)

# ---------------------------
# Save model
# ---------------------------
model.save("emotion_model.h5")
print("✅ emotion_model.h5 saved!")
