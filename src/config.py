"""Central configuration for paths, model hyperparameters, and runtime settings."""

from pathlib import Path

# Project root: Real-Time-Facial-Emotion-Detector/
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Dataset paths
DATASET_DIR: Path = BASE_DIR / "dataset"
RAW_DATA_DIR: Path = DATASET_DIR / "raw"
FER2013_CSV_PATH: Path = RAW_DATA_DIR / "fer2013.csv"
FERPLUS_DIR: Path = RAW_DATA_DIR / "ferplus"
PROCESSED_DATA_DIR: Path = DATASET_DIR / "processed"
TRAIN_DIR: Path = PROCESSED_DATA_DIR / "train"
VAL_DIR: Path = PROCESSED_DATA_DIR / "validation"
TEST_DIR: Path = PROCESSED_DATA_DIR / "test"

# Model & asset paths
SAVED_MODELS_DIR: Path = BASE_DIR / "saved_models"
MODEL_PATH: Path = SAVED_MODELS_DIR / "emotion_model.keras"
ASSETS_DIR: Path = BASE_DIR / "assets"
LOGO_PATH: Path = ASSETS_DIR / "app_logo.png"

# Image & model input configuration
IMG_HEIGHT: int = 48
IMG_WIDTH: int = 48
IMG_SIZE: tuple[int, int] = (IMG_WIDTH, IMG_HEIGHT)
IMG_CHANNELS: int = 1  # Grayscale
INPUT_SHAPE: tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
NUM_CLASSES: int = 7

# Training hyperparameters
BATCH_SIZE: int = 64
EPOCHS: int = 50
LEARNING_RATE: float = 1e-3
RANDOM_SEED: int = 42

# Face detection defaults
FACE_SCALE_FACTOR: float = 1.1
FACE_MIN_NEIGHBORS: int = 5
FACE_MIN_SIZE: tuple[int, int] = (40, 40)
FACE_PADDING_RATIO: float = 0.08

# Inference defaults
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.35
SMOOTHING_ALPHA: float = 0.4  # Exponential moving average factor for real-time stability
