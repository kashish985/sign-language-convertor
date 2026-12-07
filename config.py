"""Configuration constants for the offline Real-Time Sign Language Translator."""

from pathlib import Path
from typing import List

# Base project directories and file paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"

LANDMARKS_CSV_PATH: Path = DATA_DIR / "landmarks.csv"
MODEL_PATH: Path = MODELS_DIR / "model.pkl"
LABEL_ENCODER_PATH: Path = MODELS_DIR / "label_encoder.pkl"
CONFUSION_MATRIX_PATH: Path = BASE_DIR / "confusion_matrix.png"

# Inference confidence and stability rules (HARD REQUIREMENTS)
CONFIDENCE_THRESHOLD: float = 0.80
STABLE_FRAMES: int = 12
COOLDOWN_SECONDS: float = 0.8

# Landmark feature dimensions (21 MediaPipe hand landmarks x 3 coordinates: x, y, z)
NUM_LANDMARKS: int = 21
NUM_COORDS: int = 3
NUM_FEATURES: int = NUM_LANDMARKS * NUM_COORDS  # 63 features

# Phase 1 classes: static ASL letters A-Z excluding J and Z (motion signs),
# plus optional control classes ("space" and "del").
STATIC_LETTERS: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y",
]
SPECIAL_CLASSES: List[str] = ["space", "del"]
CLASSES: List[str] = STATIC_LETTERS + SPECIAL_CLASSES

# Data collection settings
TARGET_SAMPLES_PER_CLASS: int = 400  # Recommended 300-500 samples per class
RECORD_HOLD_GRACE_SECONDS: float = 0.55

# Webcam & MediaPipe Hands settings (tuned for 15+ FPS on laptop CPU)
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
MP_MAX_NUM_HANDS: int = 1
MP_MIN_DETECTION_CONFIDENCE: float = 0.70
MP_MIN_TRACKING_CONFIDENCE: float = 0.60

# Model training settings
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
