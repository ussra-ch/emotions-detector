"""Predict emotions from a video file and save face images with their predicted labels."""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "results" / "preprocessing_test" / "input_video.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "preprocessing_test"

MODEL_PATH = PROJECT_ROOT / "results" / "model" / "final_emotion_model.keras"
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
CASCADE = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def preprocess_face(frame, detector):
    """Detect the largest face, crop, and resize it to 48x48 grayscale."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return cv2.resize(gray[y:y+h, x:x+w], (48, 48), interpolation=cv2.INTER_AREA)


def predict_emotion(face, model):
    """Predict emotion and return the label along with its confidence probability."""
    img = face.astype(np.float32)[None, ..., None] / 255.0
    preds = model.predict(img, verbose=0)
    
    class_idx = int(np.argmax(preds))
    probability = float(np.max(preds)) * 100
    
    return EMOTIONS[class_idx], probability


def main():
    parser = argparse.ArgumentParser(description="Predict emotions from a video file and save crops.")
    parser.add_argument("video", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    # Create the output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model, detector, and video file directly
    model = keras.models.load_model(MODEL_PATH)
    detector = cv2.CascadeClassifier(str(CASCADE))
    cap = cv2.VideoCapture(str(args.video))

    print("Reading video stream ...\n")
    saved_count = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        print("Preprocessing ...")
        face = preprocess_face(frame, detector)

        if face is not None:
            emotion, prob = predict_emotion(face, model)
            current_time = datetime.now().strftime("%H:%M:%S")
            print(f"{current_time}s : {emotion} , {int(prob)}%")

            # Save the cropped face image with the emotion in its filename
            out_filename = output_dir / f"image_{saved_count}_{emotion}.png"
            cv2.imwrite(str(out_filename), face)
            print(f"Saved: {out_filename.name}\n")
            saved_count += 1

    cap.release()
    print(f"\nDone — {saved_count} face image(s) successfully saved.")


if __name__ == "__main__":
    main()