"""
dataset.py  –  Sequence Dataset Builder  |  MediaPipe + LSTM Edition
=====================================================================
Handles BOTH image-only classes AND video classes automatically:

  • IMAGE  → extract one feature vector per image, then synthesise
             AUGMENT_COPIES temporal sequences via small perturbations
             (frame-to-frame micro-jitter mimicking natural hand motion).

  • VIDEO  → extract one real feature vector per frame, then segment
             into non-overlapping windows of SEQUENCE_LENGTH frames.
             Also applies augmentation on short clips.

Output shape per sample: (SEQUENCE_LENGTH, feature_size)
  • Vowel    sequences: (30, 186)
  • Consonant sequences: (30, 126)

Usage (standalone test):
    python dataset.py
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp

from config import (
    VOWEL_DATASET_DIR, CONSONANT_DATASET_DIR,
    VOWEL_LABELS, CONSONANT_LABELS,
    NUM_VOWEL_CLASSES, NUM_CONSONANT_CLASSES,
    VOWEL_FRAME_FEATURES, CONSONANT_FRAME_FEATURES,
    SINGLE_HAND_FEATURES, BOTH_HANDS_FEATURES, FACE_FEATURES,
    FACE_KEY_INDICES,
    SEQUENCE_LENGTH, AUGMENT_COPIES,
    VALID_IMG_EXT, VALID_VID_EXT,
    MODEL_DIR, VOWEL_NPZ, CONSONANT_NPZ,
)
from utils import (
    read_image_unicode, resize_for_mediapipe,
    normalize_hand_landmarks, normalize_face_landmarks,
    augment_sequence, log,
)

# ── MediaPipe setup ────────────────────────────────────────────────────────────

_mp_hands = mp.solutions.hands
_mp_face  = mp.solutions.face_mesh

_HANDS_STATIC = _mp_hands.Hands(
    static_image_mode=True, max_num_hands=2,
    min_detection_confidence=0.30,
)
_FACE_STATIC = _mp_face.FaceMesh(
    static_image_mode=True, max_num_faces=1,
    min_detection_confidence=0.30, refine_landmarks=False,
)

_HANDS_VIDEO = _mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.40, min_tracking_confidence=0.40,
)
_FACE_VIDEO = _mp_face.FaceMesh(
    static_image_mode=False, max_num_faces=1,
    min_detection_confidence=0.40, min_tracking_confidence=0.40,
    refine_landmarks=False,
)


# ── Low-level feature extraction ──────────────────────────────────────────────

def _extract_hand_vec(hand_result) -> tuple:
    """
    Returns (right_63, left_63) or (None, None) if no hand detected.
    Applies mirror fix (webcam swaps L/R).
    """
    if not hand_result.multi_hand_landmarks:
        return None, None

    right = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    left  = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    for lm, hand_info in zip(hand_result.multi_hand_landmarks,
                             hand_result.multi_handedness):
        label = hand_info.classification[0].label
        raw   = []
        for p in lm.landmark:
            raw.extend([p.x, p.y, p.z])
        feat = normalize_hand_landmarks(np.array(raw, dtype=np.float32))
        # Mirror fix
        if label == "Right":
            left  = feat
        else:
            right = feat

    # Fallback if both ended up zero
    if not np.any(right) and not np.any(left):
        raw = []
        for p in hand_result.multi_hand_landmarks[0].landmark:
            raw.extend([p.x, p.y, p.z])
        right = normalize_hand_landmarks(np.array(raw, dtype=np.float32))

    return right, left


def _extract_face_vec(face_result) -> np.ndarray:
    """Returns (60,) face feature or zeros if no face."""
    if not face_result or not face_result.multi_face_landmarks:
        return np.zeros(FACE_FEATURES, dtype=np.float32)
    lm  = face_result.multi_face_landmarks[0].landmark
    raw = []
    for idx in FACE_KEY_INDICES:
        raw.extend([lm[idx].x, lm[idx].y, lm[idx].z])
    return normalize_face_landmarks(np.array(raw, dtype=np.float32))


def _frame_to_feature(bgr_frame, use_face: bool,
                       hands_mp, face_mp) -> np.ndarray | None:
    """
    Run MediaPipe on one BGR frame → feature vector.
    Returns (186,) if use_face else (126,), or None if no hand.
    """
    bgr_frame = resize_for_mediapipe(bgr_frame)
    rgb       = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    hand_result = hands_mp.process(rgb)
    right, left = _extract_hand_vec(hand_result)
    if right is None:
        return None

    hand_vec = np.concatenate([right, left])   # (126,)

    if use_face:
        face_result = face_mp.process(rgb)
        face_vec    = _extract_face_vec(face_result)
        return np.concatenate([hand_vec, face_vec]).astype(np.float32)
    else:
        return hand_vec.astype(np.float32)


# ── Image → sequence (static sign augmentation) ───────────────────────────────

def image_to_sequences(img_bgr, use_face: bool) -> list:
    """
    Extract features from one image, then synthesise SEQUENCE_LENGTH-frame
    sequences by repeating the feature with tiny per-frame noise.
    Returns list of (SEQUENCE_LENGTH, F) arrays (original + augmented).
    """
    feat = _frame_to_feature(img_bgr, use_face,
                             _HANDS_STATIC, _FACE_STATIC)
    if feat is None:
        return []

    F   = feat.shape[0]
    # Base sequence: repeat the same frame with micro-jitter
    base_seq = np.stack([
        feat + np.random.normal(0, 0.002, F).astype(np.float32)
        for _ in range(SEQUENCE_LENGTH)
    ])   # (T, F)

    # Augmented copies with larger perturbations
    aug_seqs = augment_sequence(base_seq, copies=AUGMENT_COPIES)
    return [base_seq] + aug_seqs   # 1 + AUGMENT_COPIES sequences


# ── Video → sequence(s) (real temporal data) ──────────────────────────────────

def video_to_sequences(video_path: str, use_face: bool) -> list:
    """
    Read a video file, extract per-frame features, then split into
    non-overlapping windows of SEQUENCE_LENGTH.  Short clips are padded.
    Also applies augmentation on each window.
    Returns list of (SEQUENCE_LENGTH, F) arrays.
    """
    cap    = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        feat = _frame_to_feature(frame, use_face,
                                 _HANDS_VIDEO, _FACE_VIDEO)
        if feat is not None:
            frames.append(feat)
    cap.release()

    if len(frames) == 0:
        return []

    F        = frames[0].shape[0]
    arr      = np.array(frames, dtype=np.float32)   # (N_frames, F)
    seqs     = []

    if len(arr) < SEQUENCE_LENGTH:
        # Pad by repeating last frame
        pad   = np.tile(arr[-1], (SEQUENCE_LENGTH - len(arr), 1))
        arr   = np.vstack([arr, pad])

    # Slide through with non-overlapping windows
    n_windows = len(arr) // SEQUENCE_LENGTH
    for i in range(n_windows):
        win = arr[i * SEQUENCE_LENGTH : (i + 1) * SEQUENCE_LENGTH]
        seqs.append(win)
        seqs.extend(augment_sequence(win, copies=AUGMENT_COPIES))

    # Leftover frames → pad into one more window
    remainder = arr[n_windows * SEQUENCE_LENGTH:]
    if len(remainder) >= SEQUENCE_LENGTH // 2:
        pad = np.tile(remainder[-1], (SEQUENCE_LENGTH - len(remainder), 1))
        win = np.vstack([remainder, pad])
        seqs.append(win)
        seqs.extend(augment_sequence(win, copies=AUGMENT_COPIES))

    return seqs


# ── Generic dataset builder ────────────────────────────────────────────────────

def _build(dataset_dir, labels, num_classes, use_face, npz_path, tag):
    """
    Build the full sequence dataset from a folder of labelled images/videos.
    Saves to .npz for fast re-loading.
    Returns X (N, T, F), y (N,).
    """
    if not os.path.isdir(dataset_dir):
        log(tag, f"ERROR: '{dataset_dir}' not found!")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)

    X_list, y_list = [], []
    total_ok = total_skip = 0

    feature_size = VOWEL_FRAME_FEATURES if use_face else CONSONANT_FRAME_FEATURES
    log(tag, f"Scanning '{dataset_dir}' — {num_classes} classes")
    log(tag, f"Sequence shape: ({SEQUENCE_LENGTH}, {feature_size})")
    log(tag, f"Face features : {'YES' if use_face else 'NO'}")
    log(tag, "-" * 65)

    for class_idx, label in enumerate(labels):
        class_folder = os.path.join(dataset_dir, label)
        if not os.path.isdir(class_folder):
            log(tag, f"  [WARN] ({label}): folder not found → skipping")
            continue

        all_files = sorted(os.listdir(class_folder))
        img_files = [f for f in all_files
                     if os.path.splitext(f)[1].lower() in VALID_IMG_EXT]
        vid_files = [f for f in all_files
                     if os.path.splitext(f)[1].lower() in VALID_VID_EXT]

        seqs_ok = seqs_skip = 0

        # ── Images ──────────────────────────────────────────────────────────
        for fname in img_files:
            img = read_image_unicode(os.path.join(class_folder, fname))
            if img is None:
                seqs_skip += 1
                continue
            new_seqs = image_to_sequences(img, use_face)
            if not new_seqs:
                seqs_skip += 1
                continue
            for seq in new_seqs:
                X_list.append(seq)
                y_list.append(class_idx)
            seqs_ok += len(new_seqs)

        # ── Videos ──────────────────────────────────────────────────────────
        for fname in vid_files:
            new_seqs = video_to_sequences(
                os.path.join(class_folder, fname), use_face
            )
            if not new_seqs:
                seqs_skip += 1
                continue
            for seq in new_seqs:
                X_list.append(seq)
                y_list.append(class_idx)
            seqs_ok += len(new_seqs)

        total_ok   += seqs_ok
        total_skip += seqs_skip
        log(tag, f"  [{class_idx:2d}] {label:5s}: "
                 f"{len(img_files):3d} imgs + {len(vid_files)} vids → "
                 f"{seqs_ok:5d} sequences | {seqs_skip} failed")

    log(tag, "-" * 65)
    log(tag, f"Total sequences : {total_ok}")
    log(tag, f"Total failed    : {total_skip}")

    if total_ok == 0:
        log(tag, "ERROR: 0 sequences extracted! Check dataset folders.")
        sys.exit(1)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list,  dtype=np.int32)
    log(tag, f"X shape: {X.shape}  |  y shape: {y.shape}")

    # Cache to disk
    np.savez_compressed(npz_path, X=X, y=y)
    log(tag, f"Saved → '{npz_path}'")

    return X, y


# ── Public API ─────────────────────────────────────────────────────────────────

def build_vowel_dataset(force_rebuild=False):
    """
    Build / load vowel sequences.
    Uses cached .npz if available (unless force_rebuild=True).
    Returns X (N, 30, 186), y (N,).
    """
    if not force_rebuild and os.path.isfile(VOWEL_NPZ):
        log("VOWELS", f"Loading cached sequences from '{VOWEL_NPZ}'")
        data = np.load(VOWEL_NPZ)
        X, y = data["X"], data["y"]
        log("VOWELS", f"X: {X.shape}  y: {y.shape}")
        return X, y
    return _build(VOWEL_DATASET_DIR, VOWEL_LABELS,
                  NUM_VOWEL_CLASSES, use_face=True,
                  npz_path=VOWEL_NPZ, tag="VOWELS")


def build_consonant_dataset(force_rebuild=False):
    """
    Build / load consonant sequences.
    Returns X (N, 30, 126), y (N,).
    """
    if not force_rebuild and os.path.isfile(CONSONANT_NPZ):
        log("CONSONANTS", f"Loading cached sequences from '{CONSONANT_NPZ}'")
        data = np.load(CONSONANT_NPZ)
        X, y = data["X"], data["y"]
        log("CONSONANTS", f"X: {X.shape}  y: {y.shape}")
        return X, y
    return _build(CONSONANT_DATASET_DIR, CONSONANT_LABELS,
                  NUM_CONSONANT_CLASSES, use_face=False,
                  npz_path=CONSONANT_NPZ, tag="CONSONANTS")


# ── Self-test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Testing VOWEL dataset")
    print("=" * 55)
    Xv, yv = build_vowel_dataset(force_rebuild=True)
    unique, counts = np.unique(yv, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  {VOWEL_LABELS[cls]:5s} → {cnt:5d} sequences")

    print("\n" + "=" * 55)
    print("  Testing CONSONANT dataset")
    print("=" * 55)
    Xc, yc = build_consonant_dataset(force_rebuild=True)
    unique, counts = np.unique(yc, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  {CONSONANT_LABELS[cls]:5s} → {cnt:5d} sequences")

    print(f"\nVowel    X: {Xv.shape}  y: {yv.shape}")
    print(f"Consonant X: {Xc.shape}  y: {yc.shape}")
