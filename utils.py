"""Landmark preprocessing and helper utilities shared by data collection, training, and inference."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from config import DATA_DIR, MODELS_DIR, NUM_COORDS, NUM_FEATURES, NUM_LANDMARKS


def ensure_directories() -> None:
    """Create data/ and models/ directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_csv_columns() -> List[str]:
    """Return CSV column names: ['label', 'x0', 'y0', 'z0', ..., 'x20', 'y20', 'z20']."""
    columns: List[str] = ["label"]
    for idx in range(NUM_LANDMARKS):
        columns.extend([f"x{idx}", f"y{idx}", f"z{idx}"])
    return columns


def normalize_landmarks(
    landmarks: Sequence[Sequence[float]] | np.ndarray,
    handedness: str = "Right",
) -> np.ndarray:
    """Normalize 21 hand landmarks (x, y, z) into a 63-element feature vector.

    Steps:
    1. Translate so the wrist (landmark 0) is at the origin (0, 0, 0).
    2. If the detected hand is 'Left', mirror x-coordinates (x -> -x) so that
       both left and right hands map to the same canonical hand geometry.
    3. Scale by the maximum Euclidean distance from the wrist so features are
       invariant to hand size and distance from the camera.
    4. Flatten to 63 float32 values (21 x 3).

    Args:
        landmarks: Sequence or array of shape (21, 3) containing (x, y, z) coordinates.
        handedness: MediaPipe handedness label ('Left' or 'Right').

    Returns:
        1D NumPy float32 array of shape (63,).
    """
    coords = np.asarray(landmarks, dtype=np.float32)
    if coords.shape != (NUM_LANDMARKS, NUM_COORDS):
        raise ValueError(
            f"Expected landmarks of shape ({NUM_LANDMARKS}, {NUM_COORDS}), got {coords.shape}."
        )

    # 1. Translate: shift wrist (landmark 0) to origin
    wrist = coords[0].copy()
    coords = coords - wrist

    # 2. Mirror left-hand x-coordinates so one model handles both hands
    if handedness.strip().lower() == "left":
        coords[:, 0] = -coords[:, 0]

    # 3. Scale by max distance from wrist (avoid division by zero)
    distances = np.linalg.norm(coords, axis=1)
    max_distance = float(np.max(distances))
    if max_distance > 1e-6:
        coords = coords / max_distance

    # 4. Flatten to 63 features
    features = coords.flatten().astype(np.float32)
    if features.shape != (NUM_FEATURES,):
        raise ValueError(f"Expected {NUM_FEATURES} flattened features, got {features.shape}.")
    return features


def extract_features_from_mediapipe(
    hand_landmarks: Any,
    handedness_label: str = "Right",
) -> np.ndarray:
    """Extract and normalize 63 features from a MediaPipe NormalizedLandmarkList.

    This single entry point is used by BOTH collect_data.py and app.py so training
    and live inference receive identically preprocessed features.
    """
    raw_coords: List[Tuple[float, float, float]] = [
        (lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark
    ]
    return normalize_landmarks(raw_coords, handedness=handedness_label)


def load_class_counts(csv_path: Path) -> Dict[str, int]:
    """Read existing sample counts per class from landmarks.csv."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return {}
    try:
        df = pd.read_csv(csv_path, usecols=["label"])
        counts = df["label"].astype(str).value_counts().to_dict()
        return {str(k): int(v) for k, v in counts.items()}
    except Exception:
        return {}


def draw_text_with_bg(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 0.65,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (30, 30, 30),
    thickness: int = 2,
    padding: int = 6,
) -> None:
    """Draw readable text with a solid dark background rectangle on an OpenCV frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = org
    top_left = (max(0, x - padding), max(0, y - text_h - padding))
    bottom_right = (min(frame.shape[1], x + text_w + padding), min(frame.shape[0], y + baseline + padding))
    cv2.rectangle(frame, top_left, bottom_right, bg_color, cv2.FILLED)
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
