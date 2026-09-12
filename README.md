# Real-Time Emotion Detector

This project detects a face in a webcam or recorded video and classifies its
expression as Angry, Disgust, Fear, Happy, Sad, Surprise, or Neutral. It uses a
custom convolutional neural network trained on FER-style 48 x 48 grayscale face
images and OpenCV for face detection and video processing.

## Results

The saved CNN achieves **64.24% accuracy** on `test_with_emotions.csv`, exceeding
the project's required 60% test accuracy.

| Emotion | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Angry | 54.27% | 58.98% | 56.53% |
| Disgust | 77.27% | 15.32% | 25.56% |
| Fear | 52.08% | 34.28% | 41.34% |
| Happy | 84.48% | 87.77% | 86.09% |
| Sad | 53.12% | 48.52% | 50.71% |
| Surprise | 77.72% | 78.10% | 77.91% |
| Neutral | 53.39% | 70.32% | 60.69% |

The model passes the educational target but is not suitable for clinical use.
In particular, Fear and Disgust have low recall, and facial expressions should
not be treated as reliable measurements of a person's mental state.

## Project structure

```text
data/
  train.csv
  test_with_emotions.csv
results/
  eda/
    average_faces.png
    class_distribution.png
    pixel_statistics.png
    sample_faces.png
    train_vs_test_faces.png
  model/
    final_emotion_model.keras
    final_emotion_model_arch.txt
    learning_curves.png
    tensorboard.png
    tensorboard_logs/
  preprocessing_test/
    input_video.mp4
    image0.png ...
scripts/
  exploratory_data_analysis.py
  train.py
  predict.py
  preprocess.py
  predict_live_stream.py
  validation_loss_accuracy.py
```

## Installation

Python 3.9 is recommended for compatibility with the saved environment and
TensorFlow installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

The import name for OpenCV is `cv2`, but its package name is `opencv-python`.
The dependency is pinned to OpenCV 4.11 because the tested OpenCV 5 wheel did
not expose `CascadeClassifier`. All dependencies are pinned to the versions
used to train and verify the submitted model so the environment is reproducible.

## Dataset

Place the provided files at:

```text
data/train.csv
data/test_with_emotions.csv
```

The CSV files are ignored by Git because they are large and can be downloaded
from the dataset source in the project brief.

## Explore the data (EDA)

```bash
python3 scripts/exploratory_data_analysis.py
```

The script loads `train.csv` and `test_with_emotions.csv` and saves plots to `results/eda/`:

- `class_distribution.png` - class balance in train vs test;
- `sample_faces.png` - two example faces per emotion;
- `train_vs_test_faces.png` - one face per emotion from train and test sets;
- `average_faces.png` - the average 48 x 48 face per emotion;
- `pixel_statistics.png` - brightness and contrast distribution.

Key facts the EDA reveals:

- 28,709 training and 7,178 test examples, all 48 x 48 grayscale faces.
- The data is imbalanced: Disgust has only 436 training samples (1.5%),
  while Happy has 7,215 (25.1%). Train and test sets share the same
  distribution, so the imbalance is not an artifact of the split.
- 1,236 training examples are exact duplicates.
- The imbalance explains why the model reaches its lowest recall on Disgust.

## Train the CNN

```bash
python3 scripts/train.py
```

The training pipeline:

- normalizes pixels to the `[0, 1]` range;
- uses a stratified 80/20 training-validation split;
- augments images using flips, rotations, and translations;
- uses three convolutional blocks with batch normalization and dropout;
- monitors `val_loss` with early stopping;
- reduces the learning rate when validation loss plateaus;
- saves only the best model checkpoint;
- writes TensorBoard logs, learning curves, and the architecture summary.

The complete architecture and rationale are documented in
`results/model/final_emotion_model_arch.txt`.

## Evaluate the model

For the concise output required by the subject:

```bash
python3 scripts/predict.py
```

Expected result:

```text
Accuracy on test set: 64.24%
```

For per-class metrics and a confusion matrix:

```bash
python3 scripts/validation_loss_accuracy.py
```

## Preprocess a video

The default input is `results/preprocessing_test/input_video.mp4`. The command
samples one frame per second, detects the largest face, and saves centered
48 x 48 grayscale PNG images.

```bash
python3 scripts/preprocess.py --max-seconds 20
```

To use another video:

```bash
python3 scripts/preprocess.py path/to/video.mp4 \
  --output-dir results/preprocessing_test \
  --max-seconds 20
```

A genuine 20-second video should produce 20 or 21 images when a face is visible
at every sampled timestamp. A shorter video cannot produce 20 unique samples.
For a longer video whose face appears after an introduction, select a 20-second
range explicitly:

```bash
python3 scripts/preprocess.py --start-seconds 3 --max-seconds 22
```

## Predict emotions from video

Recorded video, terminal output only:

```bash
python3 scripts/predict_live_stream.py \
  results/preprocessing_test/input_video.mp4 \
  --max-seconds 20
```

Recorded video with a preview window:

```bash
python3 scripts/predict_live_stream.py \
  results/preprocessing_test/input_video.mp4 \
  --max-seconds 20 \
  --display
```

Webcam:

```bash
python3 scripts/predict_live_stream.py --display
```

Press `q` in the preview window or `Ctrl+C` in the terminal to stop. Use a
smaller interval, such as `--interval 0.2`, to sample brief expressions more
frequently. This changes sampling frequency, not model accuracy.

## TensorBoard

Launch TensorBoard with:

```bash
tensorboard --logdir results/model/tensorboard_logs
```

Then open `http://localhost:6006`. The saved training curves show validation
performance plateauing with only a small train-validation gap.

## Known limitations

- Haar-cascade detection works best with one well-lit, front-facing face.
- Frames without a detected face are skipped.
- The FER dataset contains class imbalance, particularly for Disgust.
- Subtle or brief expressions may be classified as Neutral.
- Accuracy on a held-out dataset does not establish clinical reliability.
