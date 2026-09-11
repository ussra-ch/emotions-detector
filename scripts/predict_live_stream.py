
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from preprocess import create_face_detector, preprocess_face

# Define paths and emotion labels
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "model"
    / "final_emotion_model.keras"
)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def get_emotion(face, model):
    """Predict the emotion of a given face crop using the loaded model."""
    img = face.astype(np.float32)[None, ..., None] / 255.0
    return EMOTIONS[int(np.argmax(model.predict(img, verbose=0)))]


def run(interval=1.0, max_seconds=None, display=False):
    """Main loop to capture webcam frames and predict emotions."""
    model = keras.models.load_model(MODEL_PATH)
    detector = create_face_detector()

    # Always use the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    next_at = time.monotonic()
    start_time = time.monotonic()
    label = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: Failed to capture frame from webcam.")
            break

        # Calculate elapsed time from the start
        elapsed_total = time.monotonic() - start_time

        # Stop if max_seconds limit is reached
        if max_seconds and elapsed_total > max_seconds:
            break

        # Predict emotion at specified intervals
        if time.monotonic() >= next_at:
            face = preprocess_face(frame, detector)
            label = (
                get_emotion(face, model) if face is not None else "No face"
            )
            print(f"{datetime.now().strftime('%H:%M:%S')} — {label}")
            next_at += interval

        # Display the video stream if requested
        if display:
            cv2.imshow("Emotions", frame)
            cv2.putText(
                frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            # Press 'q' to exit the display window
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(
        description="Predict emotions live from the webcam."
    )
    p.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Time interval between predictions in seconds",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Maximum duration to run the script in seconds",
    )
    p.add_argument(
        "--display", action="store_true", help="Display the live video window"
    )
    args = p.parse_args()

    run(args.interval, args.max_seconds, args.display)


if __name__ == "__main__":
    main()