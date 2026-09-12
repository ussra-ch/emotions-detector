from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from preprocess import CASCADE, preprocess_face

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "model"
    / "final_emotion_model.keras"
)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def get_emotion(face, model):
  img = face.astype(np.float32)[None, ..., None] / 255.0
  return EMOTIONS[int(np.argmax(model.predict(img, verbose=0)))]


def run():
  model = keras.models.load_model(MODEL_PATH)
  detector = cv2.CascadeClassifier(str(CASCADE))

  cap = cv2.VideoCapture(0)
  label = "No face"

  print("Starting live stream detection. Press 'q' to exit.")

  while True:
    ok, frame = cap.read()
    if not ok:
      print("Error: Failed to capture frame from webcam.")
      break

    face = preprocess_face(frame, detector)
    if face is not None:
      label = get_emotion(face, model)
      current_time = datetime.now().strftime("%H:%M:%S")
      print(f"{current_time} — {label}")
    else:
      label = "No face"

    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
    )
    
    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  run()