
import argparse
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "results" / "preprocessing_test" / "input_video.mp4"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessing_test"
IMAGE_SIZE = (48, 48)


def create_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load face detector: {cascade_path}")
    return detector


def _largest_face(faces):
    return max(faces, key=lambda face: int(face[2]) * int(face[3]))


def preprocess_face(frame, detector=None):
    if frame is None or frame.size == 0:
        raise ValueError("The input frame is empty")

    if detector is None:
        detector = create_face_detector()

    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] in (3, 4):
        conversion = cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(frame, conversion)
    else:
        raise ValueError(f"Unsupported frame shape: {frame.shape}")

    detection_image = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        detection_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    if len(faces) == 0:
        return None

    x, y, width, height = _largest_face(faces)

    side = int(round(max(width, height) * 1.15))
    center_x = x + width // 2
    center_y = y + height // 2
    left = max(0, center_x - side // 2)
    top = max(0, center_y - side // 2)
    right = min(gray.shape[1], left + side)
    bottom = min(gray.shape[0], top + side)
    left = max(0, right - side)
    top = max(0, bottom - side)

    face = gray[top:bottom, left:right]
    if face.size == 0:
        return None

    return cv2.resize(face, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def preprocess_video(
    video_path,
    output_dir,
    sample_interval=1.0,
    max_seconds=None,
    start_seconds=0.0,
):
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than zero")
    if start_seconds < 0:
        raise ValueError("start_seconds cannot be negative")
    if max_seconds is not None and max_seconds < start_seconds:
        raise ValueError("max_seconds cannot be earlier than start_seconds")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else None
    if duration is not None:
        print(f"Video duration: {duration:.2f}s")
        if max_seconds is not None and duration < max_seconds:
            print(
                f"Warning: requested {max_seconds:.1f}s, but the video is only "
                f"{duration:.2f}s long."
            )

    detector = create_face_detector()
    saved_paths = []
    sample_time = start_seconds

    try:
        while max_seconds is None or sample_time <= max_seconds:
            capture.set(cv2.CAP_PROP_POS_MSEC, sample_time * 1000.0)
            success, frame = capture.read()
            if not success:
                break

            face = preprocess_face(frame, detector)
            if face is None:
                print(f"No face detected at {sample_time:.1f}s; skipping frame")
            else:
                output_path = output_dir / f"image{len(saved_paths)}.png"
                if not cv2.imwrite(str(output_path), face):
                    raise RuntimeError(f"Could not save image: {output_path}")
                saved_paths.append(output_path)
                print(f"Saved {output_path.name} from {sample_time:.1f}s")

            sample_time += sample_interval
    finally:
        capture.release()

    return saved_paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract centered 48x48 grayscale faces from a video."
    )
    parser.add_argument("video", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between samples (default: 1)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Stop after this video timestamp",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start sampling at this video timestamp (default: 0)",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    paths = preprocess_video(
        args.video,
        args.output_dir,
        sample_interval=args.interval,
        max_seconds=args.max_seconds,
        start_seconds=args.start_seconds,
    )
    print(f"Preprocessing complete: saved {len(paths)} face image(s)")


if __name__ == "__main__":
    main()
