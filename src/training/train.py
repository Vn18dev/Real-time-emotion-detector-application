"""Train the EmotionCNN model on processed facial expression directories."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers

from src.config import (
    BATCH_SIZE,
    EPOCHS,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_PATH,
    RANDOM_SEED,
    TRAIN_DIR,
    VAL_DIR,
)
from src.models.emotion_cnn import build_emotion_cnn
from src.utils.emotion_labels import EMOTION_CLASSES


def build_datasets(
    train_dir: Path,
    val_dir: Path,
    batch_size: int = BATCH_SIZE,
) -> tuple[tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    """Load train and validation image datasets and compute balanced class weights."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=list(EMOTION_CLASSES),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=list(EMOTION_CLASSES),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=IMG_SIZE,
        shuffle=False,
    )

    # Extract integer labels to balance underrepresented classes (e.g. disgust)
    y_train_int = np.concatenate(
        [np.argmax(y.numpy(), axis=1) for _, y in train_ds], axis=0
    )
    classes = np.unique(y_train_int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_int)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

    augmentation = tf.keras.Sequential(
        [
            layers.Rescaling(1.0 / 255.0),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="train_augmentation",
    )
    rescaling = layers.Rescaling(1.0 / 255.0)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=autotune
    ).prefetch(autotune)
    val_ds = val_ds.map(
        lambda x, y: (rescaling(x), y), num_parallel_calls=autotune
    ).prefetch(autotune)

    return train_ds, val_ds, class_weight_dict


def train(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    model_path: Path = MODEL_PATH,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.callbacks.History:
    """Train EmotionCNN and save the best checkpoint to model_path."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, class_weights = build_datasets(train_dir, val_dir, batch_size)

    model = build_emotion_cnn(learning_rate=learning_rate)

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=cb_list,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Facial Emotion CNN.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--val-dir", type=Path, default=VAL_DIR)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    train(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        model_path=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
