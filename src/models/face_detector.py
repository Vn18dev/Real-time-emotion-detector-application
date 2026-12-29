"""Face detection wrapper using OpenCV Haar Cascades (with optional MediaPipe backend)."""

import cv2
import numpy as np

from src.config import FACE_MIN_NEIGHBORS, FACE_MIN_SIZE, FACE_SCALE_FACTOR


class FaceDetector:
    """Detects human faces in BGR frames and returns (x, y, w, h) bounding boxes."""

    def __init__(
        self,
        backend: str = "haar",
        scale_factor: float = FACE_SCALE_FACTOR,
        min_neighbors: int = FACE_MIN_NEIGHBORS,
        min_size: tuple[int, int] = FACE_MIN_SIZE,
    ) -> None:
        self.backend = backend.lower()
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        self._haar_cascade = None
        self._mp_detector = None

        if self.backend == "haar":
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)
            if self._haar_cascade.empty():
                raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        elif self.backend == "mediapipe":
            try:
                import mediapipe as mp

                self._mp_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=0, min_detection_confidence=0.5
                )
            except Exception as exc:
                raise RuntimeError(
                    "MediaPipe face detection backend requested but unavailable."
                ) from exc
        else:
            raise ValueError(f"Unsupported face detector backend: {backend!r}")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect faces in a BGR image and return sorted (x, y, w, h) bounding boxes."""
        if frame is None or frame.size == 0:
            return []

        if self.backend == "haar":
            return self._detect_haar(frame)
        return self._detect_mediapipe(frame)

    def _detect_haar(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame
        )
        gray = cv2.equalizeHist(gray)
        faces = self._haar_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        # Sort largest face first
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def _detect_mediapipe(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        h_img, w_img = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mp_detector.process(rgb)
        if not results.detections:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for det in results.detections:
            rel = det.location_data.relative_bounding_box
            x = max(0, int(rel.xmin * w_img))
            y = max(0, int(rel.ymin * h_img))
            w = min(w_img - x, int(rel.width * w_img))
            h = min(h_img - y, int(rel.height * h_img))
            if w >= self.min_size[0] and h >= self.min_size[1]:
                boxes.append((x, y, w, h))

        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes
