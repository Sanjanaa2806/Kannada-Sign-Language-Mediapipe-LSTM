"""
config.py  –  Kannada Sign Language  |  MediaPipe + LSTM Edition
=================================================================
Two separate LSTM models:
  • Vowel model     (10 classes)  — hand + face landmarks per frame
  • Consonant model (34 classes)  — hand landmarks per frame only
"""

import os

# ── Labels ────────────────────────────────────────────────────────────────────

VOWEL_LABELS = [
    "ಅ", "ಅಂ", "ಇ", "ಈ", "ಉ",
    "ಊ", "ಎ", "ಏ", "ಐ", "ಔ",
]
NUM_VOWEL_CLASSES = len(VOWEL_LABELS)          # 10

CONSONANT_LABELS = [
    "ಕ", "ಖ", "ಗ", "ಘ", "ಙ",
    "ಚ", "ಛ", "ಜ", "ಝ", "ಞ",
    "ಟ", "ಠ", "ಡ", "ಢ", "ಣ",
    "ತ", "ಥ", "ದ", "ಧ", "ನ",
    "ಪ", "ಫ", "ಬ", "ಭ", "ಮ",
    "ಯ", "ರ", "ಲ", "ಳ", "ವ",
    "ಶ", "ಷ", "ಸ", "ಹ",
]
NUM_CONSONANT_CLASSES = len(CONSONANT_LABELS)  # 34

# ── Dataset paths ─────────────────────────────────────────────────────────────

VOWEL_DATASET_DIR     = "dataset_vowels"
CONSONANT_DATASET_DIR = "dataset_consonants"

# ── Model / output paths ──────────────────────────────────────────────────────

MODEL_DIR                = "model_lstm"
VOWEL_MODEL_PATH         = os.path.join(MODEL_DIR, "vowel_lstm.h5")
CONSONANT_MODEL_PATH     = os.path.join(MODEL_DIR, "consonant_lstm.h5")
VOWEL_LABELS_PATH        = os.path.join(MODEL_DIR, "vowel_labels.json")
CONSONANT_LABELS_PATH    = os.path.join(MODEL_DIR, "consonant_labels.json")
VOWEL_HISTORY_PLOT       = os.path.join(MODEL_DIR, "vowel_history.png")
CONSONANT_HISTORY_PLOT   = os.path.join(MODEL_DIR, "consonant_history.png")
VOWEL_CONFUSION_PLOT     = os.path.join(MODEL_DIR, "vowel_confusion.png")
CONSONANT_CONFUSION_PLOT = os.path.join(MODEL_DIR, "consonant_confusion.png")

# Preprocessed numpy arrays (cached so dataset.py only runs once)
VOWEL_NPZ     = os.path.join(MODEL_DIR, "vowel_sequences.npz")
CONSONANT_NPZ = os.path.join(MODEL_DIR, "consonant_sequences.npz")

# ── MediaPipe landmark dimensions ────────────────────────────────────────────

NUM_HAND_LANDMARKS   = 21
COORDS_PER_POINT     = 3                                   # x, y, z
SINGLE_HAND_FEATURES = NUM_HAND_LANDMARKS * COORDS_PER_POINT   # 63
BOTH_HANDS_FEATURES  = SINGLE_HAND_FEATURES * 2               # 126

NUM_FACE_KEYPOINTS = 20
FACE_FEATURES      = NUM_FACE_KEYPOINTS * COORDS_PER_POINT    # 60

# Feature sizes per frame
VOWEL_FRAME_FEATURES    = BOTH_HANDS_FEATURES + FACE_FEATURES  # 186
CONSONANT_FRAME_FEATURES = BOTH_HANDS_FEATURES                 # 126

# Key face landmark indices (eyes, nose, mouth, chin)
FACE_KEY_INDICES = [
    70, 63, 300, 293,      # Eyebrows
    33, 133, 362, 263,     # Eye corners
    1, 4,                  # Nose
    61, 291, 13, 14, 17,   # Mouth
    234, 454,              # Cheeks
    152, 10, 9,            # Chin + Forehead
]

# ── LSTM sequence settings ────────────────────────────────────────────────────

# Number of frames in one sequence fed to the LSTM.
# • For IMAGE datasets:  we synthesise temporal sequences by applying
#   small random perturbations to a single static frame (data augmentation).
# • For VIDEO datasets (3 letters that have videos): we extract real frames.
SEQUENCE_LENGTH = 20      # frames per clip

# How many augmented sequences to generate per image sample
AUGMENT_COPIES  = 15

# ── Training hyperparameters ─────────────────────────────────────────────────

TEST_SIZE     = 0.15
VAL_SIZE      = 0.15
RANDOM_SEED   = 42
BATCH_SIZE    = 32
EPOCHS        = 40
LEARNING_RATE = 0.001

# ── Real-time prediction ──────────────────────────────────────────────────────

CAMERA_INDEX          = 0
CONFIDENCE_THRESHOLD  = 0.55
# Rolling buffer: keep last SEQUENCE_LENGTH frames for live inference
LIVE_SEQUENCE_LENGTH  = SEQUENCE_LENGTH
STABLE_FRAMES         = 10         # consecutive stable preds before append
APPEND_COOLDOWN_SEC   = 2.0
FONT_PATH             = r"C:\Users\Dell\Downloads\Mediapipe+LSTM\assets\Noto_Sans_Kannada\NotoSansKannada-VariableFont_wdth,wght.ttf"

# ── Index mappings ────────────────────────────────────────────────────────────

VOWEL_INDEX_TO_LABEL     = {i: l for i, l in enumerate(VOWEL_LABELS)}
CONSONANT_INDEX_TO_LABEL = {i: l for i, l in enumerate(CONSONANT_LABELS)}

# ── Valid video / image extensions ───────────────────────────────────────────

VALID_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
