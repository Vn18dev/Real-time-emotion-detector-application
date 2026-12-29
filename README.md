# Real-Time Facial Emotion Detection 😊

A real-time facial emotion detection application built using Deep Learning, OpenCV, and Streamlit. The system detects faces from webcam input or uploaded images and predicts the facial emotion expressed by each detected face.

The project uses a Convolutional Neural Network (CNN) trained on the FER2013 dataset to classify facial expressions into seven emotion categories.

## ✨ Features

- Real-time facial emotion detection using a webcam.
- Facial emotion prediction from uploaded images.
- Face detection and localization using OpenCV.
- CNN-based facial emotion classification.
- Prediction confidence scores.
- Support for multiple faces in an image.
- Interactive Streamlit web interface.
- Deployment support through Streamlit Community Cloud.

## 🧠 Supported Emotions

The model classifies facial expressions into the following seven categories:

| Emotion | Description |
|---|---|
| Angry | Expression associated with anger |
| Disgust | Expression associated with disgust |
| Fear | Expression associated with fear |
| Happy | Smiling or happy expression |
| Neutral | Neutral facial expression |
| Sad | Expression associated with sadness |
| Surprise | Surprised facial expression |

## ⚙️ System Overview

The application follows this processing pipeline:

```text
Webcam / Uploaded Image
          |
          v
    Image Acquisition
          |
          v
    Face Detection
       (OpenCV)
          |
          v
    Face Extraction
          |
          v
 Image Preprocessing
   - Grayscale
   - Resize to 48x48
   - Normalization
          |
          v
    CNN Classifier
          |
          v
 Emotion Prediction
          |
          v
 Confidence Score
          |
          v
 Display Results
```

## 📊 Dataset

The project uses the **FER2013 (Facial Expression Recognition 2013)** dataset.

- Total images: 35,887
- Image dimensions: 48 × 48 pixels
- Image format: Grayscale
- Number of emotion classes: 7

Dataset structure:

```text
dataset/
├── raw/
│   └── FER2013/
│       ├── train/
│       │   ├── angry/
│       │   ├── disgust/
│       │   ├── fear/
│       │   ├── happy/
│       │   ├── neutral/
│       │   ├── sad/
│       │   └── surprise/
│       └── test/
│           ├── angry/
│           ├── disgust/
│           ├── fear/
│           ├── happy/
│           ├── neutral/
│           ├── sad/
│           └── surprise/
│
└── processed/
    ├── train/
    ├── val/
    └── test/
```

The dataset is organized into training, validation, and testing subsets before model training.

**Dataset source:** [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

## 🏗️ Model Architecture

The project uses a Convolutional Neural Network (CNN) for facial emotion classification.

### Input

- Image size: 48 × 48 pixels
- Channels: 1 (Grayscale)

### Output

Seven emotion probabilities, with the highest probability selected as the predicted emotion.

The trained model is saved in Keras format:

```text
saved_models/
└── emotion_model.keras
```

## 🖥️ Application

The Streamlit application provides two main input methods:

### 1. Live Webcam Detection

- Captures frames from the webcam.
- Detects faces in the video stream.
- Predicts the emotion for each detected face.
- Displays emotion labels and confidence scores.

### 2. Image Upload

- Upload an image containing one or more faces.
- Detects available faces.
- Predicts the facial emotion for each detected face.
- Displays the annotated image and prediction results.

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Real-Time-Facial-Emotion-Detector.git
```

### 2. Navigate to the Project Directory

```bash
cd Real-Time-Facial-Emotion-Detector
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Usage

### Prepare the Dataset

After placing the FER2013 dataset inside `dataset/raw/FER2013/`, run:

```bash
python -m src.training.prepare_dataset
```

### Train the Model

```bash
python -m src.training.train
```

### Evaluate the Model

```bash
python -m src.training.evaluate
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## ☁️ Streamlit Deployment

The application can be deployed using **Streamlit Community Cloud**.

1. Push the project repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the repository.
5. Set the main application file to:

```text
app.py
```

6. Deploy the application.

**Note:** Live webcam functionality may require HTTPS and appropriate WebRTC network connectivity. Image upload functionality can be used independently.

## 📁 Project Structure

```text
Real-Time-Facial-Emotion-Detector/
│
├── dataset/
│   ├── raw/
│   │   └── FER2013/
│   └── processed/
│       ├── train/
│       ├── val/
│       └── test/
│
├── src/
│   ├── models/
│   │   ├── emotion_cnn.py
│   │   └── face_detector.py
│   │
│   ├── training/
│   │   ├── prepare_dataset.py
│   │   ├── train.py
│   │   └── evaluate.py
│   │
│   ├── inference/
│   │   └── predictor.py
│   │
│   ├── utils/
│   │   ├── image_processing.py
│   │   ├── emotion_labels.py
│   │   └── visualization.py
│   │
│   └── config.py
│
├── saved_models/
│   └── emotion_model.keras
│
├── app.py
├── requirements.txt
├── packages.txt
├── .gitignore
└── README.md
```

## ⚠️ Limitations

- Prediction accuracy depends on image quality and lighting conditions.
- Facial expressions do not necessarily represent a person's actual emotional state.
- Occlusion, extreme head angles, and multiple overlapping faces may affect detection.
- FER2013 contains relatively low-resolution images.
- Real-time webcam performance depends on available hardware and network conditions.

## 🔮 Future Improvements

- Improve classification performance using larger datasets.
- Experiment with deeper CNN architectures.
- Add face tracking for smoother real-time predictions.
- Improve detection under low-light conditions.
- Add performance metrics and confusion matrix visualization.
- Optimize inference for faster webcam processing.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Streamlit
- Streamlit-WebRTC
- Scikit-learn
- Matplotlib

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering Student

GitHub: [VN-18](https://github.com/Vn18dev)

Electronics and Telecommunication Engineering

## 📄 License

This project is intended for educational and research purposes. Add an appropriate open-source license before distributing the repository.
