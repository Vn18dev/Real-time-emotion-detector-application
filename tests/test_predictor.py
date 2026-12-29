"""Unit tests for emotion labels, image preprocessing, CNN architecture, and predictor."""

import unittest
from unittest.mock import patch

import numpy as np

from src.config import INPUT_SHAPE, MODEL_PATH, NUM_CLASSES
from src.inference.predictor import EmotionPrediction, EmotionPredictor
from src.models.emotion_cnn import build_emotion_cnn
from src.models.face_detector import FaceDetector
from src.utils.emotion_labels import EMOTION_CLASSES, get_emotion_meta
from src.utils.image_processing import crop_face_with_padding, prepare_face_batch, preprocess_face


class TestEmotionDetector(unittest.TestCase):
    def test_emotion_classes_count_and_meta(self) -> None:
        self.assertEqual(len(EMOTION_CLASSES), NUM_CLASSES)
        self.assertEqual(NUM_CLASSES, 7)
        for key in EMOTION_CLASSES:
            meta = get_emotion_meta(key)
            self.assertEqual(meta.key, key)
            self.assertTrue(meta.hex_color.startswith("#"))

    def test_preprocess_face_output_shape_and_range(self) -> None:
        dummy_bgr = np.random.randint(0, 256, size=(120, 120, 3), dtype=np.uint8)
        tensor = preprocess_face(dummy_bgr)
        self.assertEqual(tensor.shape, INPUT_SHAPE)
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_crop_and_batch_preparation(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        roi = crop_face_with_padding(frame, (50, 50, 60, 60))
        self.assertGreater(roi.size, 0)

        batch = prepare_face_batch(frame, [(50, 50, 60, 60), (10, 10, 40, 40)])
        self.assertEqual(batch.shape, (2, 48, 48, 1))

    def test_emotion_cnn_build_and_forward_pass(self) -> None:
        model = build_emotion_cnn()
        x = np.random.rand(2, *INPUT_SHAPE).astype(np.float32)
        y = model.predict(x, verbose=0)
        self.assertEqual(y.shape, (2, NUM_CLASSES))
        np.testing.assert_allclose(y.sum(axis=1), np.ones(2), atol=1e-5)

    def test_face_detector_handles_blank_frame(self) -> None:
        detector = FaceDetector(backend="haar")
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(blank), [])

    @unittest.skipUnless(MODEL_PATH.exists(), "Saved model file not present")
    def test_emotion_predictor_with_mocked_face_box(self) -> None:
        predictor = EmotionPredictor(model_path=MODEL_PATH, use_smoothing=False)
        frame = np.random.randint(0, 256, size=(200, 200, 3), dtype=np.uint8)

        with patch.object(predictor.face_detector, "detect", return_value=[(20, 20, 80, 80)]):
            preds = predictor.predict_frame(frame)

        self.assertEqual(len(preds), 1)
        pred = preds[0]
        self.assertIsInstance(pred, EmotionPrediction)
        self.assertIn(pred.emotion, EMOTION_CLASSES)
        self.assertGreaterEqual(pred.confidence, 0.0)
        self.assertLessEqual(pred.confidence, 1.0)
        self.assertEqual(set(pred.probabilities.keys()), set(EMOTION_CLASSES))
        np.testing.assert_allclose(sum(pred.probabilities.values()), 1.0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
