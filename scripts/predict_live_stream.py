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


def next_image_number(output_dir):
  """Return the next free image number without overwriting earlier captures."""
  numbers = []
  for image_path in output_dir.glob("image_*_*.png"):
    try:
      numbers.append(int(image_path.name.split("_", 2)[1]))
    except (IndexError, ValueError):
      continue
  return max(numbers, default=-1) + 1


def run():
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  model = keras.models.load_model(MODEL_PATH)
  detector = cv2.CascadeClassifier(str(CASCADE))

  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    raise RuntimeError("Could not open the webcam.")

  label = "No face"
  image_number = next_image_number(OUTPUT_DIR)

  print("Starting live stream detection. Press 'q' to exit.")

  while True:
    ok, frame = cap.read()
    if not ok:
      print("Error: Failed to capture frame from webcam.")
      break

    face = preprocess_face(frame, detector)
    if face is not None:
      label, confidence = predict_emotion(face, model)
      current_time = datetime.now().strftime("%H:%M:%S")

      filename = f"image_{image_number}_{label}.png"
      output_path = OUTPUT_DIR / filename
      if not cv2.imwrite(str(output_path), face):
        print(f"Could not save: {filename}\n")
      else:
        print("Preprocessing ...")
        print(f"{current_time}s : {label} , {int(confidence)}%")
        print(f"Saved: {filename}\n")
        image_number += 1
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
