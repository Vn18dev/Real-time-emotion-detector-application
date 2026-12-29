"""Streamlit UI for Real-Time Facial Emotion Detection."""

import tempfile
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from av import VideoFrame
from PIL import Image
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_webrtc import (
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)

from src.config import DEFAULT_CONFIDENCE_THRESHOLD, LOGO_PATH, MODEL_PATH, SMOOTHING_ALPHA
from src.inference.predictor import EmotionPredictor
from src.utils.emotion_labels import get_emotion_meta
from src.utils.visualization import build_probability_bar_chart, draw_emotion_overlay


class EmotionVideoProcessor(VideoProcessorBase):
    """Process browser webcam frames and return annotated BGR video."""

    def __init__(self, predictor: EmotionPredictor, show_prob_bars: bool) -> None:
        self.predictor = predictor
        self.show_prob_bars = show_prob_bars
        self.tracker = None
        self.tracked_bbox: tuple[int, int, int, int] | None = None
        self.last_predictions: list = []
        self.frame_count = 0
        self.detect_interval = 4
        self.emotion_interval = 6

    @staticmethod
    def _create_tracker():
        """Create the fastest available OpenCV tracker."""
        for tracker_name in ("TrackerKCF_create", "TrackerCSRT_create"):
            tracker_factory = getattr(cv2, tracker_name, None)
            if tracker_factory is not None:
                return tracker_factory()
        return None

    def _start_tracker(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> bool:
        tracker = self._create_tracker()
        if tracker is None:
            return False
        try:
            tracker.init(frame, bbox)
        except cv2.error:
            return False
        self.tracker = tracker
        self.tracked_bbox = bbox
        return True

    def _update_tracker(self, frame: np.ndarray) -> bool:
        if self.tracker is None or self.tracked_bbox is None:
            return False
        success, bbox = self.tracker.update(frame)
        if not success:
            self.tracker = None
            self.tracked_bbox = None
            return False
        x, y, w, h = (int(value) for value in bbox)
        if w <= 0 or h <= 0:
            self.tracker = None
            self.tracked_bbox = None
            return False
        self.tracked_bbox = (x, y, w, h)
        return True

    def recv(self, frame: VideoFrame) -> VideoFrame:
        bgr_frame = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        tracking_ok = self._update_tracker(bgr_frame)

        if (
            self.frame_count == 1
            or self.frame_count % self.detect_interval == 0
            or not tracking_ok
        ):
            detected = self.predictor.face_detector.detect(bgr_frame)
            if detected:
                primary_bbox = detected[0]
                if (
                    self.tracked_bbox is None
                    or self.frame_count == 1
                    or self.frame_count % self.detect_interval == 0
                ):
                    self._start_tracker(bgr_frame, primary_bbox)
                self.tracked_bbox = primary_bbox
            else:
                self.tracker = None
                self.tracked_bbox = None
                self.last_predictions = []

        if self.tracked_bbox is None:
            predictions = []
        elif (
            self.frame_count == 1
            or self.frame_count % self.emotion_interval == 0
            or not self.last_predictions
        ):
            predictions = self.predictor.predict_bboxes(
                bgr_frame,
                [self.tracked_bbox],
            )
            self.last_predictions = predictions
        else:
            predictions = self.last_predictions
            if predictions:
                predictions[0].bbox = self.tracked_bbox

        annotated = draw_emotion_overlay(
            bgr_frame,
            predictions,
            show_confidence=True,
            show_prob_bars=self.show_prob_bars,
        )
        return VideoFrame.from_ndarray(annotated, format="bgr24")


def _build_rtc_configuration() -> dict:
    """Use public STUN by default and optional TURN credentials from secrets."""
    configuration = {
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }
    try:
        turn = st.secrets["webrtc"]["turn"]
    except (KeyError, StreamlitSecretNotFoundError):
        return configuration

    if not isinstance(turn, Mapping):
        return configuration

    turn_url = turn.get("url")
    username = turn.get("username")
    credential = turn.get("credential")
    if turn_url and username and credential:
        configuration["iceServers"].append(
            {
                "urls": [turn_url] if isinstance(turn_url, str) else turn_url,
                "username": username,
                "credential": credential,
            }
        )
    return configuration


@st.cache_resource(show_spinner="Loading emotion recognition model...")
def load_predictor(
    model_path: str,
    detector_backend: str,
    confidence_threshold: float,
    use_smoothing: bool,
) -> EmotionPredictor:
    """Cache the EmotionPredictor across Streamlit reruns."""
    return EmotionPredictor(
        model_path=model_path,
        detector_backend=detector_backend,
        confidence_threshold=confidence_threshold,
        use_smoothing=use_smoothing,
        smoothing_alpha=SMOOTHING_ALPHA,
    )


def _render_prediction_metrics(predictions: list) -> None:
    """Display primary face emotion badge and probability bar chart."""
    if not predictions:
        st.info("No face detected in the current frame.")
        return

    primary = predictions[0]
    meta = get_emotion_meta(primary.emotion)
    col1, col2 = st.columns(2)
    col1.metric("Detected Emotion", f"{meta.emoji} {meta.label}")
    col2.metric("Confidence", f"{primary.confidence * 100:.1f}%")

    fig = build_probability_bar_chart(primary.probabilities)
    st.plotly_chart(fig, use_container_width=True)


def run_app() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Real-Time Facial Emotion Detector",
        page_icon="🎭",
        layout="wide",
    )

    # Sidebar controls
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=120)
        st.title("Controls")

        mode = st.radio(
            "Input Mode",
            options=["Live Webcam", "Upload Image", "Snapshot Camera", "Upload Video"],
            index=0,
        )

        detector_backend = st.selectbox(
            "Face Detector",
            options=["haar", "mediapipe"],
            index=0,
            help="Haar Cascade is fastest on CPU; MediaPipe is more robust to head angles.",
        )

        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.05,
        )

        use_smoothing = st.checkbox("Temporal Smoothing (Webcam)", value=True)
        show_prob_bars = st.checkbox("Overlay Mini Probability Bars", value=True)

        st.divider()
        st.caption("Gender: not inferred")
        st.caption(
            "Emotion recognition is intended for both male and female faces. "
            "This app does not classify or display gender."
        )
        st.caption(f"Model: `{MODEL_PATH.name}`")
        if not MODEL_PATH.exists():
            st.error("Model file not found. Train or generate `saved_models/emotion_model.keras`.")
            st.stop()

    st.title("🎭 Real-Time Facial Emotion Detector")
    st.caption(
        "Detects faces and classifies 7 facial expressions "
        "(Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) for male and female faces "
        "using a custom CNN. Gender is not inferred."
    )
    st.caption(
        "The current FER2013-based model does not contain gender labels, so "
        "gender-specific accuracy has not been validated. Results can vary by face, "
        "lighting, angle, ethnicity, age, and expression intensity."
    )

    try:
        predictor = load_predictor(
            str(MODEL_PATH),
            detector_backend=detector_backend,
            confidence_threshold=confidence_threshold,
            use_smoothing=use_smoothing,
        )
    except Exception as exc:
        st.error(f"Failed to initialize predictor: {exc}")
        st.stop()

    if mode == "Live Webcam":
        st.info(
            "Click **START** in the webcam player. Your browser will request camera "
            "permission and process video through the Streamlit server."
        )
        live_predictor = load_predictor(
            str(MODEL_PATH),
            detector_backend=detector_backend,
            confidence_threshold=confidence_threshold,
            use_smoothing=False,
        )
        webrtc_streamer(
            key="emotion-live-webcam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=_build_rtc_configuration(),
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            video_processor_factory=lambda: EmotionVideoProcessor(
                predictor=live_predictor,
                show_prob_bars=show_prob_bars,
            ),
            async_processing=False,
        )
        st.caption(
            "The emotion and confidence badge is drawn on the live video. "
            "Use Snapshot Camera if WebRTC is blocked by your network."
        )

    elif mode == "Snapshot Camera":
        img_file = st.camera_input("Take a photo")
        if img_file is not None:
            pil_img = Image.open(img_file).convert("RGB")
            bgr_frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            predictor.reset_smoothing()
            preds = predictor.predict_frame(bgr_frame)
            annotated = draw_emotion_overlay(
                bgr_frame, preds, show_confidence=True, show_prob_bars=show_prob_bars
            )
            col1, col2 = st.columns([3, 2])
            col1.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col2:
                _render_prediction_metrics(preds)

    elif mode == "Upload Image":
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            bgr_frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            predictor.reset_smoothing()
            preds = predictor.predict_frame(bgr_frame)
            annotated = draw_emotion_overlay(
                bgr_frame, preds, show_confidence=True, show_prob_bars=show_prob_bars
            )

            col1, col2 = st.columns([3, 2])
            col1.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col2:
                st.write(f"**Faces detected:** {len(preds)}")
                _render_prediction_metrics(preds)

    elif mode == "Upload Video":
        uploaded_vid = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_vid is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp:
                tmp.write(uploaded_vid.read())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            frame_slot = st.empty()
            stats_slot = st.empty()
            predictor.reset_smoothing()

            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    preds = predictor.predict_frame(frame)
                    annotated = draw_emotion_overlay(
                        frame, preds, show_confidence=True, show_prob_bars=show_prob_bars
                    )
                    frame_slot.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )
                    with stats_slot.container():
                        _render_prediction_metrics(preds)
            finally:
                cap.release()
                Path(tmp_path).unlink(missing_ok=True)
