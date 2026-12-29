"""OpenCV frame overlays and Plotly/Matplotlib chart helpers."""

from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go

from src.utils.emotion_labels import EMOTION_CLASSES, get_emotion_meta


def draw_emotion_overlay(
    frame: np.ndarray,
    predictions: list[Any],
    show_confidence: bool = True,
    show_prob_bars: bool = False,
) -> np.ndarray:
    """Annotate a BGR frame with bounding boxes, emotion labels, and optional probability bars."""
    annotated = frame.copy()

    for pred in predictions:
        x, y, w, h = pred.bbox
        meta = get_emotion_meta(pred.emotion)
        color = meta.bgr_color

        # Main bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        # Corner accents for a clean modern look
        corner_len = max(10, min(w, h) // 5)
        thickness = 3
        cv2.line(annotated, (x, y), (x + corner_len, y), color, thickness)
        cv2.line(annotated, (x, y), (x, y + corner_len), color, thickness)
        cv2.line(annotated, (x + w, y), (x + w - corner_len, y), color, thickness)
        cv2.line(annotated, (x + w, y), (x + w, y + corner_len), color, thickness)
        cv2.line(annotated, (x, y + h), (x + corner_len, y + h), color, thickness)
        cv2.line(annotated, (x, y + h), (x, y + h - corner_len), color, thickness)
        cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
        cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)

        # Label badge above bounding box
        label_text = (
            f"{meta.label} {pred.confidence * 100:.1f}%"
            if show_confidence
            else meta.label
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, font, font_scale, font_thickness
        )

        badge_y1 = max(0, y - text_h - baseline - 10)
        badge_y2 = max(text_h + baseline + 10, y)
        cv2.rectangle(
            annotated,
            (x, badge_y1),
            (x + text_w + 12, badge_y2),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label_text,
            (x + 6, badge_y2 - baseline - 4),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

        # Optional mini probability bars next to the face
        if show_prob_bars and pred.probabilities:
            bar_x = x + w + 8
            if bar_x + 110 < annotated.shape[1]:
                for idx, emo in enumerate(EMOTION_CLASSES):
                    prob = float(pred.probabilities.get(emo, 0.0))
                    bar_y = y + idx * 18
                    if bar_y + 14 > annotated.shape[0]:
                        break
                    emo_color = get_emotion_meta(emo).bgr_color
                    cv2.rectangle(
                        annotated, (bar_x, bar_y), (bar_x + 80, bar_y + 12), (40, 40, 40), cv2.FILLED
                    )
                    fill_w = int(80 * np.clip(prob, 0.0, 1.0))
                    if fill_w > 0:
                        cv2.rectangle(
                            annotated, (bar_x, bar_y), (bar_x + fill_w, bar_y + 12), emo_color, cv2.FILLED
                        )
                    cv2.putText(
                        annotated,
                        emo[:3].upper(),
                        (bar_x + 84, bar_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )

    return annotated


def build_probability_bar_chart(probabilities: dict[str, float]) -> go.Figure:
    """Create a horizontal Plotly bar chart of emotion class probabilities."""
    emotions = list(EMOTION_CLASSES)
    labels = [f"{get_emotion_meta(e).emoji} {get_emotion_meta(e).label}" for e in emotions]
    values = [round(float(probabilities.get(e, 0.0)) * 100.0, 2) for e in emotions]
    colors = [get_emotion_meta(e).hex_color for e in emotions]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Emotion Confidence Breakdown",
        xaxis=dict(title="Confidence (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=10, r=15, t=40, b=25),
        template="plotly_dark",
    )
    return fig
