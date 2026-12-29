# Real-Time Facial Emotion Detector

A modular deep-learning application for real-time facial emotion recognition using **TensorFlow/Keras**, **OpenCV**, **MediaPipe**, and **Streamlit**. Classifies 7 facial expressions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) from live webcam streams, snapshots, images, and videos.

The emotion model is intended to work for both male and female faces. The app
does not infer or display gender. The current FER2013-based model does not
include gender labels, so gender-specific accuracy has not been validated.

## Project Structure

```text
Real-Time-Facial-Emotion-Detector/
├── dataset/
│   ├── raw/
│   │   ├── fer2013.csv
│   │   └── ferplus/
│   └── processed/
│       ├── train/<emotion>/
│       ├── validation/<emotion>/
│       └── test/<emotion>/
├── src/
│   ├── app.py
│   ├── config.py
│   ├── models/
│   │   ├── emotion_cnn.py
│   │   └── face_detector.py
│   ├── training/
│   │   ├── preprocess.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── inference/
│   │   └── predictor.py
│   └── utils/
│       ├── emotion_labels.py
│       ├── image_processing.py
│       └── visualization.py
├── saved_models/
│   └── emotion_model.keras
├── assets/
│   └── app_logo.png
├── tests/
│   └── test_predictor.py
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
└── packages.txt
```

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App

```bash
streamlit run app.py
```

### 3. Train on FER2013

1. Place `fer2013.csv` inside `dataset/raw/`.
2. Export PNG splits (`train/`, `validation/`, `test/`):
   ```bash
   python -m src.training.preprocess
   ```
3. Train the CNN:
   ```bash
   python -m src.training.train --epochs 50
   ```
4. Evaluate on the test split:
   ```bash
   python -m src.training.evaluate --save-cm assets/confusion_matrix.png
   ```

### 4. Run Tests

```bash
pytest -v
```

## Streamlit Cloud Deployment

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create a new app with:
   - Repository: your GitHub repository
   - Branch: your default branch
   - Main file path: `app.py`
3. Use `requirements.txt` as the dependency file. Streamlit Cloud installs
   `streamlit-webrtc`, `av`, and the OpenCV contrib headless package for
   browser WebRTC and KCF face tracking.
4. Deploy. Streamlit Cloud provides HTTPS, which browser webcams require.
5. Open the deployed app, select **Live Webcam**, and click **START**. Allow
   camera permission when the browser asks.

The live webcam uses browser WebRTC instead of server-side `cv2.VideoCapture`,
so it works with Streamlit Cloud. Public STUN is configured by default.
Restrictive corporate or school networks may require TURN; add optional TURN
credentials in Streamlit secrets:

```toml
[webrtc.turn]
url = "turn:your-turn-server.example.com:3478"
username = "your-turn-user"
credential = "your-turn-password"
```

If WebRTC is blocked, use **Snapshot Camera** as a browser-camera fallback.
