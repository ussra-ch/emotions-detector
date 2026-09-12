from datetime import datetime
from pathlib import Path

import cv2
from tensorflow import keras

from preprocess import CASCADE, preprocess_face, predict_emotion

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "model"
    / "final_emotion_model.keras"
)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "preprocessing_test"

def run():
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  model = keras.models.load_model(MODEL_PATH)
  detector = cv2.CascadeClassifier(str(CASCADE))

  cap = cv2.VideoCapture(0)
  label = "No face"

  while True:
    ok, frame = cap.read()
    if not ok:
      print("Error: Failed to capture frame from webcam.")
      break

    face = preprocess_face(frame, detector)
    if face is not None:
      label, confidence = predict_emotion(face, model)
      current_time = datetime.now().strftime("%H:%M:%S")

      print("Preprocessing ...")
      print(f"{current_time}s : {label} , {int(confidence)}%")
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


run()
