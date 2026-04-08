# Kannada Sign Language Recognition
## MediaPipe + LSTM Edition — Complete Setup & Run Guide

---

## What Changed from MLP → LSTM

| Aspect | Old (MLP) | New (LSTM) |
|---|---|---|
| Input | Single frame → flat vector | 30-frame sequence → temporal pattern |
| Model | Dense MLP | Bidirectional LSTM + Dense head |
| Image handling | 1 feature vector per image | Synthesises 6 sequences per image |
| Video handling | Not used | Real frame-by-frame extraction |
| Live inference | Single-frame scoring | Rolling 30-frame window |
| Why better | Cannot learn motion | Captures hand movement over time |

---

## Folder Structure (after setup)

```
Kannada_Sign_Full-main/          ← Your EXISTING project folder
│
├── dataset_vowels/              ← Your existing dataset (unchanged)
│   ├── ಅ/
│   ├── ಅಂ/
│   └── ...
│
├── dataset_consonants/          ← Your existing dataset (unchanged)
│   ├── ಕ/
│   ├── ಖ/
│   └── ...
│
├── assets/
│   └── NotoSansKannada-Regular.ttf   ← Keep your existing font
│
├── model_lstm/                  ← Created automatically during training
│   ├── vowel_lstm.h5
│   ├── consonant_lstm.h5
│   ├── vowel_labels.json
│   ├── consonant_labels.json
│   ├── vowel_sequences.npz      ← Cached dataset (speeds up re-training)
│   └── consonant_sequences.npz
│
├── config.py           ← NEW (replace old one)
├── utils.py            ← NEW (replace old one)
├── dataset.py          ← NEW (replace old one)
├── train_vowels.py     ← NEW (replace old one)
├── train_consonants.py ← NEW (replace old one)
├── predict.py          ← NEW (replace old one)
└── requirements.txt    ← NEW (replace old one)
```

---

## Step 1 — Install Python (if not already)

1. Download Python **3.10.x** from https://www.python.org/downloads/
   - ⚠️ Do NOT use Python 3.11+ (TensorFlow 2.13 requires 3.10)
2. During installation: ✅ Check **"Add Python to PATH"**
3. Verify in terminal:
   ```
   python --version
   ```
   Should print: `Python 3.10.x`

---

## Step 2 — Open Project in VS Code

1. Open **VS Code**
2. `File → Open Folder` → select your `Kannada_Sign_Full-main` folder
3. Open terminal inside VS Code: `` Ctrl + ` ``

---

## Step 3 — Create a Virtual Environment

Run these commands in the VS Code terminal:

```bash
# Create virtual environment
python -m venv venv

# Activate it  (Windows)
venv\Scripts\activate

# Activate it  (Mac / Linux)
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

## Step 4 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:
- `tensorflow 2.13` — LSTM training & inference
- `mediapipe 0.10.9` — hand + face landmark detection
- `opencv-python` — webcam & image reading
- `scikit-learn` — train/test split, metrics
- `matplotlib + seaborn` — plots and confusion matrices
- `Pillow` — Kannada Unicode text rendering

> **Installation takes 5–10 minutes** depending on internet speed.

---

## Step 5 — Copy the New Files

Copy all 6 new files into your project folder (replacing the old ones):

```
config.py
utils.py
dataset.py
train_vowels.py
train_consonants.py
predict.py
requirements.txt
```

Your dataset folders (`dataset_vowels/`, `dataset_consonants/`) and
the `assets/` folder **stay exactly as they are**.

---

## Step 6 — Build Vowel Dataset & Train Vowel Model

```bash
python train_vowels.py
```

What happens:
1. Scans `dataset_vowels/` — reads every image AND video
2. For each **image**: generates 6 synthetic 30-frame sequences (1 base + 5 augmented)
3. For each **video**: extracts real frames into 30-frame windows + augmentation
4. Trains a Bidirectional LSTM for 100 epochs (early stopping applies)
5. Saves `model_lstm/vowel_lstm.h5`
6. Saves `model_lstm/vowel_sequences.npz` (cached, so rebuilding is fast)
7. Prints accuracy report + saves confusion matrix plot

**Expected time**: 10–40 min depending on dataset size and GPU availability.

---

## Step 7 — Build Consonant Dataset & Train Consonant Model

```bash
python train_consonants.py
```

Same process for consonants (34 classes, hand-only features).

**Expected time**: 20–60 min.

---

## Step 8 — Run Real-Time Prediction

```bash
python predict.py
```

The webcam window opens and shows:
- Large Kannada character prediction (top-left)
- Confidence percentage and bar
- Which model won (VOWEL or CONSONANT)
- Rolling 30-frame buffer fill indicator
- Both model confidence scores (top-right)
- Accumulated text buffer (bottom)

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |
| `C` | Clear text buffer |
| `SPACE` | Add space to text |
| `V` | Force VOWEL model only |
| `N` | Force CONSONANT model only |
| `A` | AUTO mode (default — best of both) |
| `R` | Reset rolling window buffer |

---

## Troubleshooting

### "No module named mediapipe"
```bash
pip install mediapipe==0.10.9
```

### "No module named tensorflow"
```bash
pip install tensorflow==2.13.0
```

### "model not found" when running predict.py
You must train both models first:
```bash
python train_vowels.py
python train_consonants.py
```

### "0 sequences extracted"
- Check that `dataset_vowels/` and `dataset_consonants/` exist
- Check that the subfolder names **exactly match** the Kannada labels in `config.py`
- Run `python dataset.py` to test dataset loading independently

### Webcam not opening
Change `CAMERA_INDEX = 0` to `CAMERA_INDEX = 1` in `config.py`

### Prediction too slow (low FPS)
In `config.py`, reduce `LIVE_SEQUENCE_LENGTH` from 30 to 15:
```python
LIVE_SEQUENCE_LENGTH = 15
```
Then retrain.

### Want to force dataset rebuild (ignore cache)
```bash
python dataset.py
```
Or in Python:
```python
from dataset import build_vowel_dataset
build_vowel_dataset(force_rebuild=True)
```

---

## How the LSTM System Works (Quick Summary)

```
Your Dataset
(images + videos)
      │
      ▼
MediaPipe extracts
hand + face landmarks
per frame
      │
      ▼
Each image → 6 synthetic
30-frame sequences
Each video → real
30-frame windows
      │
      ▼
Bidirectional LSTM
learns temporal patterns
(how hands MOVE, not just
their static shape)
      │
      ▼
Live webcam:
rolling 30-frame buffer →
both models score it →
highest confidence wins
```

---

## Retraining Tips

- If accuracy is low, increase `AUGMENT_COPIES` in `config.py` (default: 5)
- If training is very slow, reduce `EPOCHS` from 100 to 50 (early stopping usually kicks in before 100)
- Delete `model_lstm/vowel_sequences.npz` if you add new data to the dataset — this forces a full rebuild
