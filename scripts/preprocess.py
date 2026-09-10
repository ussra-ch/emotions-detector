"""Extract 48x48 grayscale face images from a video."""

import argparse
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT  = PROJECT_ROOT / "results" / "preprocessing_test" / "input_video.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "preprocessing_test"

CASCADE = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def create_face_detector():
    return cv2.CascadeClassifier(str(CASCADE))


def preprocess_face(frame, detector=None):
    """Return a 48x48 grayscale face crop, or None if no face found."""
    if detector is None:
        detector = create_face_detector()

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return cv2.resize(gray[y:y+h, x:x+w], (48, 48))


def main():
    parser = argparse.ArgumentParser(description="Save face images from a video.")
    parser.add_argument("video",          nargs="?",   type=Path,  default=DEFAULT_INPUT)
    parser.add_argument("--output-dir",                type=Path,  default=DEFAULT_OUTPUT)
    parser.add_argument("--interval",                  type=float, default=1.0)
    parser.add_argument("--start-seconds",             type=float, default=0.0)
    parser.add_argument("--max-seconds",               type=float, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap      = cv2.VideoCapture(str(args.video))
    detector = create_face_detector()
    saved    = []
    t        = args.start_seconds

    while args.max_seconds is None or t <= args.max_seconds:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break

        face = preprocess_face(frame, detector)
        if face is None:
            print(f"{t:.1f}s — no face")
        else:
            out = output_dir / f"image{len(saved)}.png"
            cv2.imwrite(str(out), face)
            saved.append(out)
            print(f"{t:.1f}s — saved {out.name}")

        t += args.interval

    cap.release()
    print(f"\nDone — {len(saved)} image(s) saved.")


if __name__ == "__main__":
    main()
