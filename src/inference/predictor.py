"""End-to-end face detection + CNN emotion prediction with optional temporal smoothing."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

from src.config import DEFAULT_CONFIDENCE_THRESHOLD, MODEL_PATH, SMOOTHING_ALPHA
from src.models.face_detector import FaceDetector
from src.utils.emotion_labels import EMOTION_CLASSES
from src.utils.image_processing import prepare_face_batch


@dataclass
class EmotionPrediction:
    """Prediction output for a single detected face."""

    bbox: tuple[int, int, int, int]
    emotion: str
    confidence: float
    probabilities: dict[str, float]


class EmotionPredictor:
    """Runs face detection and emotion classification on BGR frames."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        detector_backend: str = "haar",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        use_smoothing: bool = True,
        smoothing_alpha: float = SMOOTHING_ALPHA,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained emotion model not found at {self.model_path}. "
                "Run training or generate an initial model first."
            )

        self.model: tf.keras.Model = tf.keras.models.load_model(self.model_path)
        self.face_detector = FaceDetector(backend=detector_backend)
        self.confidence_threshold = confidence_threshold
        self.use_smoothing = use_smoothing
        self.smoothing_alpha = smoothing_alpha
        self._ema_probs: Optional[np.ndarray] = None

    def reset_smoothing(self) -> None:
        """Reset temporal smoothing state (call when switching video/camera streams)."""
        self._ema_probs = None

    def predict_frame(self, frame: np.ndarray) -> list[EmotionPrediction]:
        """Detect all faces in a BGR frame and predict emotion probabilities for each."""
        if frame is None or frame.size == 0:
            return []

        bboxes = self.face_detector.detect(frame)
        return self.predict_bboxes(frame, bboxes)

    def predict_bboxes(
        self,
        frame: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
    ) -> list[EmotionPrediction]:
        """Predict emotions for caller-provided face boxes without re-detecting."""
        if not bboxes:
            return []

        batch = prepare_face_batch(frame, bboxes)
        if batch.shape[0] == 0:
            return []

        raw_probs = self.model.predict(batch, verbose=0)

        results: list[EmotionPrediction] = []
        for idx, bbox in enumerate(bboxes[: raw_probs.shape[0]]):
            probs = raw_probs[idx].astype(np.float64)

            # Apply EMA smoothing to the primary (largest) face for live video stability
            if self.use_smoothing and idx == 0:
                if self._ema_probs is None:
                    self._ema_probs = probs.copy()
                else:
                    self._ema_probs = (
                        self.smoothing_alpha * probs
                        + (1.0 - self.smoothing_alpha) * self._ema_probs
                    )
                probs = self._ema_probs

            top_idx = int(np.argmax(probs))
            top_conf = float(probs[top_idx])
            top_emotion = (
                EMOTION_CLASSES[top_idx]
                if top_conf >= self.confidence_threshold
                else "neutral"
            )

            prob_dict = {
                EMOTION_CLASSES[i]: float(probs[i])
                for i in range(len(EMOTION_CLASSES))
            }

            results.append(
                EmotionPrediction(
                    bbox=bbox,
                    emotion=top_emotion,
                    confidence=top_conf,
                    probabilities=prob_dict,
                )
            )

        return results
