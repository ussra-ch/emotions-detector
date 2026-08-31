import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix


EMOTION_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]


def plot_learning_curves(history, output_path):
    metrics = history.history
    epochs = range(1, len(metrics["loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, metrics["loss"], label="Training loss")
    axes[0].plot(epochs, metrics["val_loss"], label="Validation loss")
    axes[0].set_title("Model loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, metrics["accuracy"], label="Training accuracy")
    axes[1].plot(
        epochs,
        metrics["val_accuracy"],
        label="Validation accuracy",
    )
    axes[1].set_title("Model accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    
    
    
    
    
def evaluate_test_set(verbose=0):
    project_root = Path(__file__).resolve().parents[1]

    test_path = project_root / "data" / "test_with_emotions.csv"
    model_path = (
        project_root
        / "results"
        / "model"
        / "final_emotion_model.keras"
    )

    test_df = pd.read_csv(test_path)

    X_test = np.stack(
        test_df["pixels"].apply(
            lambda text: np.fromstring(
                text,
                dtype=np.uint8,
                sep=" ",
            )
        )
    )

    X_test = X_test.reshape(-1, 48, 48, 1)
    X_test = X_test.astype(np.float32) / 255.0

    y_test = test_df["emotion"].to_numpy(dtype=np.uint8)

    model = keras.models.load_model(model_path)

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=verbose,
    )

    probabilities = model.predict(X_test, verbose=verbose)
    predictions = np.argmax(probabilities, axis=1)

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4%}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=EMOTION_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    return test_loss, test_accuracy


if __name__ == "__main__":
    evaluate_test_set(verbose=1)
