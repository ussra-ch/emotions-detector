"""Predict emotions from a webcam or video file."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from preprocess import preprocess_face, create_face_detector

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "model" / "final_emotion_model.keras"
EMOTIONS   = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def get_emotion(face, model):
    img = face.astype(np.float32)[None, ..., None] / 255.0
    return EMOTIONS[int(np.argmax(model.predict(img, verbose=0)))]


def run(source=0, interval=1.0, max_seconds=None, display=False):
    model    = keras.models.load_model(MODEL_PATH)
    detector = create_face_detector()
    cap      = cv2.VideoCapture(source)
    next_at = time.monotonic() if isinstance(source, int) else 0.0
    label    = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        elapsed = time.monotonic() if isinstance(source, int) else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if max_seconds and elapsed > max_seconds:
            break

        if elapsed >= next_at:
            face  = preprocess_face(frame, detector)
            label = get_emotion(face, model) if face is not None else "No face"
            print(f"{datetime.now().strftime('%H:%M:%S')} — {label}")
            next_at += interval

        if display:
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("Emotions", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",        nargs="?", default="0")
    p.add_argument("--interval",    type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--display",     action="store_true")
    args = p.parse_args()

    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    run(source, args.interval, args.max_seconds, args.display)


if __name__ == "__main__":
    main()
