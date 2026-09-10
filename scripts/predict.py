from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tensorflow import keras


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = PROJECT_ROOT / "data" / "test_with_emotions.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "model" / "final_emotion_model.keras"

def convert_pixels(pixel_string):
    return np.fromstring(pixel_string, dtype=np.uint8, sep=" ")

def load_test_data():
    test_data = pd.read_csv(TEST_PATH)
    images = np.stack(test_data["pixels"].apply(convert_pixels))

    if images.shape[1] != 48 * 48:
        raise ValueError("Every test image must contain exactly 2304 pixels")

    images = images.reshape(-1, 48, 48, 1).astype(np.float32) / 255.0
    labels = test_data["emotion"].to_numpy(dtype=np.uint8)
    return images, labels

images, labels = load_test_data()
model = keras.models.load_model(MODEL_PATH)
_, accuracy = model.evaluate(images, labels, verbose=0)
print(f"Accuracy on test set: {accuracy:.2%}")

