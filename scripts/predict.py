"""Evaluate the trained emotion classifier on the labelled test set."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tensorflow import keras


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = PROJECT_ROOT / "data" / "test_with_emotions.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "model" / "final_emotion_model.keras"


def load_test_data():
    test_data = pd.read_csv(TEST_PATH)
    images = np.stack(
        test_data["pixels"].map(
            lambda pixels: np.fromstring(pixels, dtype=np.uint8, sep=" ")
        )
    )

    if images.shape[1] != 48 * 48:
        raise ValueError("Every test image must contain exactly 2304 pixels")

    images = images.reshape(-1, 48, 48, 1).astype(np.float32) / 255.0
    labels = test_data["emotion"].to_numpy(dtype=np.uint8)
    return images, labels


def main():
    if not TEST_PATH.exists():
        sys.exit(f"Test dataset not found: {TEST_PATH}")
    if not MODEL_PATH.exists():
        sys.exit(f"Trained model not found: {MODEL_PATH}")

    images, labels = load_test_data()
    model = keras.models.load_model(MODEL_PATH)
    _, accuracy = model.evaluate(images, labels, verbose=0)
    print(f"Accuracy on test set: {accuracy:.2%}")


if __name__ == "__main__":
    main()
