import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from validation_loss_accuracy import plot_learning_curves

project_root = Path(__file__).resolve().parents[1]
train_path = project_root / "data" / "train.csv"
MODEL_DIR = project_root / "results" / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "final_emotion_model.keras"
TENSORBOARD_LOG_DIR = MODEL_DIR / "tensorboard_logs"
LEARNING_CURVES_PATH = MODEL_DIR / "learning_curves.png"
ARCHITECTURE_PATH = MODEL_DIR / "final_emotion_model_arch.txt"



data = pd.read_csv(train_path)

print(data.columns)
print("----")
print(data.shape)
print("----")
print(data.isna().sum())
print("----")
print(data["emotion"].value_counts().sort_index())
print("----")


emotions = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}


# rsma d awl imaaaage
# first_row = data.iloc[0]

# pixels = np.fromstring(
#     first_row["pixels"],
#     dtype=np.uint8,
#     sep=" ",
# )

# image = pixels.reshape(48, 48)
# plt.imshow(image, cmap="gray")
# plt.show()

X = np.stack(
    data["pixels"].apply(
        lambda pixel_string: np.fromstring(
            pixel_string,
            dtype=np.uint8,
            sep=" ",
        )
    )
)

y = data["emotion"].to_numpy(dtype=np.uint8)
X = X.reshape(-1, 48, 48, 1)

# print("X shape:", X.shape)
# print("y shape:", y.shape)

# Neural networks generally train more smoothly with values between 0 and 1
X = X.astype(np.float32) / 255.0

X_train, X_validation, y_train, y_validation = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Validation images:", X_validation.shape)
print("Validation labels:", y_validation.shape)
print("Normalized range:", X_train.min(), X_train.max())

model = keras.Sequential([
    layers.Input(shape=(48, 48, 1)),

    # Create slightly varied training images.
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomTranslation(height_factor=0.05, width_factor=0.05),

    # Feature block 1
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Dropout(0.20),

    # Feature block 2
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Dropout(0.25),

    # Feature block 3
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Dropout(0.30),

    # Classification
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.40),
    layers.Dense(7, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

with ARCHITECTURE_PATH.open("w", encoding="utf-8") as architecture_file:
    model.summary(print_fn=lambda line: architecture_file.write(line + "\n"))

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    ),
    keras.callbacks.TensorBoard(
        log_dir=TENSORBOARD_LOG_DIR,
    ),
]
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_validation, y_validation),
    epochs=50,
    batch_size=64,
    callbacks=callbacks,
)
plot_learning_curves(
    history,
    LEARNING_CURVES_PATH,
)
model.summary()
