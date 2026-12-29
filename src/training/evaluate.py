"""Evaluate a trained EmotionCNN model on the processed test split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from src.config import BATCH_SIZE, IMG_SIZE, MODEL_PATH, TEST_DIR
from src.utils.emotion_labels import EMOTION_CLASSES


def evaluate(
    test_dir: Path = TEST_DIR,
    model_path: Path = MODEL_PATH,
    batch_size: int = BATCH_SIZE,
    save_cm_path: Path | None = None,
) -> dict[str, float]:
    """Compute test loss/accuracy, print classification report, and optionally save confusion matrix."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = tf.keras.models.load_model(model_path)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=list(EMOTION_CLASSES),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=IMG_SIZE,
        shuffle=False,
    )

    rescaling = tf.keras.layers.Rescaling(1.0 / 255.0)
    test_ds_norm = test_ds.map(lambda x, y: (rescaling(x), y))

    loss, acc = model.evaluate(test_ds_norm, verbose=1)
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds_norm], axis=0)
    y_pred_probs = model.predict(test_ds_norm, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=list(EMOTION_CLASSES), digits=4))

    if save_cm_path is not None:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(EMOTION_CLASSES))
        disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
        ax.set_title("Test Set Confusion Matrix")
        fig.tight_layout()
        save_cm_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_cm_path, dpi=150)
        plt.close(fig)

    return {"test_loss": float(loss), "test_accuracy": float(acc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Facial Emotion CNN on test data.")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--save-cm", type=Path, default=None)
    args = parser.parse_args()

    metrics = evaluate(
        test_dir=args.test_dir,
        model_path=args.model,
        batch_size=args.batch_size,
        save_cm_path=args.save_cm,
    )
    print(f"Evaluation metrics: {metrics}")


if __name__ == "__main__":
    main()
