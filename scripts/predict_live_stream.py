"""Predict facial emotions from a webcam or recorded video stream."""

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
from tensorflow import keras

from preprocess import create_face_detector, preprocess_face


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "results" / "model" / "final_emotion_model.keras"
EMOTION_NAMES = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)


def parse_source(value):
    """Interpret an integer string as a camera index, otherwise as a path."""
    try:
        return int(value)
    except ValueError:
        video_path = Path(value).expanduser()
        if not video_path.is_file():
            raise argparse.ArgumentTypeError(f"Video not found: {video_path}")
        return str(video_path)


def predict_emotion(face, model):
    """Return the most likely emotion and its probability."""
    model_input = face.astype(np.float32)[None, ..., None] / 255.0
    probabilities = model.predict(model_input, verbose=0)[0]
    emotion_index = int(np.argmax(probabilities))
    return EMOTION_NAMES[emotion_index], float(probabilities[emotion_index])


def stream_time_seconds(capture, is_camera, started_at):
    if is_camera:
        return time.monotonic() - started_at
    return capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0


def run_stream(source=0, interval=1.0, max_seconds=None, display=False):
    if interval <= 0:
        raise ValueError("interval must be greater than zero")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    is_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        source_name = f"camera {source}" if is_camera else source
        raise RuntimeError(f"Could not open video stream: {source_name}")

    print("Loading emotion model ...")
    model = keras.models.load_model(MODEL_PATH)
    detector = create_face_detector()
    started_at = time.monotonic()
    next_prediction_at = 0.0
    prediction_count = 0
    current_label = "No prediction"

    print("Reading video stream ...")
    print("Press q in the preview window or Ctrl+C in the terminal to stop.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            elapsed = stream_time_seconds(capture, is_camera, started_at)
            if max_seconds is not None and elapsed > max_seconds:
                break

            if elapsed >= next_prediction_at:
                print("\nPreprocessing ...")
                face = preprocess_face(frame, detector)
                timestamp = datetime.now().strftime("%H:%M:%S")

                if face is None:
                    current_label = "No face detected"
                    print(f"{timestamp} : No face detected")
                else:
                    emotion, probability = predict_emotion(face, model)
                    current_label = f"{emotion}: {probability:.0%}"
                    print(f"{timestamp} : {emotion} , {probability:.0%}")
                    prediction_count += 1

                # Advance relative to the sampling schedule, not processing time.
                while next_prediction_at <= elapsed:
                    next_prediction_at += interval

            if display:
                cv2.putText(
                    frame,
                    current_label,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Emotion detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if display:
            cv2.destroyAllWindows()

    print(f"\nStream ended. Completed {prediction_count} prediction(s).")
    return prediction_count


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict one facial emotion per second from a webcam or video."
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=parse_source,
        default=0,
        help="Camera index or video path (default: camera 0)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between predictions (default: 1)",
    )
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show the video and latest prediction in a window",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        run_stream(
            source=args.source,
            interval=args.interval,
            max_seconds=args.max_seconds,
            display=args.display,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
    except KeyboardInterrupt:
        print("\nStopped by user.")


if __name__ == "__main__":
    main()
