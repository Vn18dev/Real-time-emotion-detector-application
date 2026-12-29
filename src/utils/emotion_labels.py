"""Emotion label definitions, display metadata, and color palettes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmotionMeta:
    """Display and color metadata for a single emotion class."""

    key: str
    label: str
    emoji: str
    hex_color: str
    bgr_color: tuple[int, int, int]


EMOTION_CLASSES: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

EMOTION_METADATA: dict[str, EmotionMeta] = {
    "angry": EmotionMeta(
        key="angry",
        label="Angry",
        emoji="😠",
        hex_color="#EF4444",
        bgr_color=(68, 68, 239),
    ),
    "disgust": EmotionMeta(
        key="disgust",
        label="Disgust",
        emoji="🤢",
        hex_color="#84CC16",
        bgr_color=(22, 204, 132),
    ),
    "fear": EmotionMeta(
        key="fear",
        label="Fear",
        emoji="😨",
        hex_color="#A855F7",
        bgr_color=(247, 85, 168),
    ),
    "happy": EmotionMeta(
        key="happy",
        label="Happy",
        emoji="😄",
        hex_color="#22C55E",
        bgr_color=(94, 197, 34),
    ),
    "neutral": EmotionMeta(
        key="neutral",
        label="Neutral",
        emoji="😐",
        hex_color="#94A3B8",
        bgr_color=(184, 163, 148),
    ),
    "sad": EmotionMeta(
        key="sad",
        label="Sad",
        emoji="😢",
        hex_color="#3B82F6",
        bgr_color=(246, 130, 59),
    ),
    "surprise": EmotionMeta(
        key="surprise",
        label="Surprise",
        emoji="😲",
        hex_color="#F59E0B",
        bgr_color=(11, 158, 245),
    ),
}

# FER2013 integer label mapping (0..6) matches alphabetical order of EMOTION_CLASSES
FER2013_INT_TO_EMOTION: dict[int, str] = {
    idx: name for idx, name in enumerate(EMOTION_CLASSES)
}

EMOTION_TO_INT: dict[str, int] = {
    name: idx for idx, name in enumerate(EMOTION_CLASSES)
}


def get_emotion_meta(emotion_key: str) -> EmotionMeta:
    """Return EmotionMeta for a given emotion key (case-insensitive)."""
    normalized = emotion_key.strip().lower()
    if normalized not in EMOTION_METADATA:
        raise ValueError(f"Unknown emotion key: {emotion_key!r}")
    return EMOTION_METADATA[normalized]
