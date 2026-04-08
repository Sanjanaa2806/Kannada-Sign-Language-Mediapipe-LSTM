"""
utils.py  –  Shared helpers  |  MediaPipe + LSTM Edition
=========================================================
"""

import json
import numpy as np
import cv2

# ── Logging ───────────────────────────────────────────────────────────────────

def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# ── File I/O helpers ──────────────────────────────────────────────────────────

def read_image_unicode(path: str):
    """cv2.imread that handles Unicode / non-ASCII paths (Windows safe)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def resize_for_mediapipe(img, max_size: int = 640):
    """Downsample if larger than max_size (keeps aspect ratio)."""
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img
    scale = max_size / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def save_label_map(index_to_label: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in index_to_label.items()}, f,
                  ensure_ascii=False, indent=2)


def load_label_map(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


import os   # noqa – imported late to avoid circular; OK for this module


# ── Normalisation helpers ─────────────────────────────────────────────────────

def normalize_hand_landmarks(raw: np.ndarray) -> np.ndarray:
    """
    Translate hand landmarks to wrist-origin, then scale by max distance.
    raw : (63,) – x0,y0,z0, x1,y1,z1, … x20,y20,z20
    """
    pts = raw.reshape(21, 3)
    pts = pts - pts[0]                      # wrist → origin
    scale = np.max(np.abs(pts)) + 1e-8
    return (pts / scale).flatten()


def normalize_face_landmarks(raw: np.ndarray) -> np.ndarray:
    """
    Centre face keypoints on their mean, scale by max distance.
    raw : (60,) – 20 keypoints × 3
    """
    pts = raw.reshape(-1, 3)
    pts = pts - pts.mean(axis=0)
    scale = np.max(np.abs(pts)) + 1e-8
    return (pts / scale).flatten()


# ── Sequence augmentation ─────────────────────────────────────────────────────

def augment_sequence(seq: np.ndarray,
                     copies: int = 5,
                     noise_std: float = 0.004,
                     scale_range: tuple = (0.92, 1.08),
                     shift_range: float = 0.03) -> list:
    """
    Given one sequence (T, F), produce `copies` augmented variants
    by adding Gaussian noise, random scaling, and small translation.
    Returns list of (T, F) arrays (NOT including the original).
    """
    T, F = seq.shape
    results = []
    for _ in range(copies):
        aug = seq.copy()

        # Additive noise
        aug += np.random.normal(0, noise_std, (T, F)).astype(np.float32)

        # Per-sequence random scale
        scale = np.random.uniform(*scale_range)
        aug   *= scale

        # Small uniform shift
        shift = np.random.uniform(-shift_range, shift_range, (1, F)).astype(np.float32)
        aug  += shift

        aug = np.clip(aug, -1.5, 1.5)
        results.append(aug)
    return results


# ── Kannada text rendering (Pillow-based, same as original) ──────────────────

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


def put_kannada_text(frame, text, position=(10, 10),
                     font_size=60, color=(255, 255, 255)):
    """Draw Kannada Unicode text onto a BGR OpenCV frame."""
    from config import FONT_PATH

    if not _PIL_AVAILABLE:
        cv2.putText(frame, text, position,
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        return frame

    try:
        font  = ImageFont.truetype(FONT_PATH, font_size)
    except Exception:
        font  = ImageFont.load_default()

    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font,
              fill=(color[2], color[1], color[0]))   # RGB
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def draw_semi_transparent_rect(frame, pt1, pt2, alpha=0.5):
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def confidence_bar(frame, conf, origin=(10, 10), width=200, height=14):
    x, y = origin
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    filled = int(conf * width)
    color  = (0, 220, 80) if conf >= 0.70 else (0, 180, 255) if conf >= 0.50 else (80, 80, 255)
    cv2.rectangle(frame, (x, y), (x + filled, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (130, 130, 130), 1)
