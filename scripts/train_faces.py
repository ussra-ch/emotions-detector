from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Path("results/eda").mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv("data/train.csv")
print(train_df.shape[0])  #rows  28709  big data 
print(train_df.shape[1]) #columns   2
emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

fig, axes = plt.subplots(1, 7, figsize=(14, 2.5))

for i, name in enumerate(emotions):
  img = np.fromstring(
      train_df[train_df["emotion"] == i].iloc[0]["pixels"],
      dtype=np.uint8,
      sep=" ",
  ).reshape(48, 48)

  axes[i].imshow(img, cmap="gray")
  axes[i].set_title(name)
  axes[i].axis("off")

plt.tight_layout()
plt.savefig("results/eda/train_faces.png", dpi=150)
plt.close()

