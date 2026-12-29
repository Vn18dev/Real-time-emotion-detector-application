"""Image preprocessing helpers for face crops and CNN inference."""

import cv2
import numpy as np

from src.config import FACE_PADDING_RATIO, IMG_SIZE


def crop_face_with_padding(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float = FACE_PADDING_RATIO,
) -> np.ndarray:
    """Extract a face ROI from a frame with optional proportional padding."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = bbox
    pad_w = int(w * padding_ratio)
    pad_h = int(h * padding_ratio)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w_img, x + w + pad_w)
    y2 = min(h_img, y + h + pad_h)

    return frame[y1:y2, x1:x2]


def preprocess_face(
    face_roi: np.ndarray,
    target_size: tuple[int, int] = IMG_SIZE,
    apply_clahe: bool = True,
) -> np.ndarray:
    """Convert a face ROI to a normalized (H, W, 1) float32 tensor for the CNN."""
    if face_roi.size == 0:
        raise ValueError("Cannot preprocess an empty face ROI.")

    if face_roi.ndim == 3 and face_roi.shape[2] == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    elif face_roi.ndim == 3 and face_roi.shape[2] == 4:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGRA2GRAY)
    else:
        gray = face_roi.copy()

    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)

    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=-1)


def prepare_face_batch(
    frame: np.ndarray,
    bboxes: list[tuple[int, int, int, int]],
    target_size: tuple[int, int] = IMG_SIZE,
    apply_clahe: bool = True,
) -> np.ndarray:
    """Crop and preprocess all detected faces in a frame into a (N, H, W, 1) batch."""
    if not bboxes:
        return np.empty((0, target_size[1], target_size[0], 1), dtype=np.float32)

    tensors = []
    for bbox in bboxes:
        roi = crop_face_with_padding(frame, bbox)
        if roi.size == 0:
            continue
        tensors.append(preprocess_face(roi, target_size=target_size, apply_clahe=apply_clahe))

    if not tensors:
        return np.empty((0, target_size[1], target_size[0], 1), dtype=np.float32)

    return np.stack(tensors, axis=0)
