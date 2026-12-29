"""Convert raw FER2013 (and optional FER+) CSV data into processed PNG folders."""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import FER2013_CSV_PATH, IMG_HEIGHT, IMG_WIDTH, PROCESSED_DATA_DIR
from src.utils.emotion_labels import EMOTION_CLASSES, FER2013_INT_TO_EMOTION

USAGE_TO_SPLIT = {
    "Training": "train",
    "PublicTest": "validation",
    "PrivateTest": "test",
}


def ensure_processed_dirs(output_dir: Path) -> None:
    """Create train/validation/test subdirectories for all 7 emotions."""
    for split in ("train", "validation", "test"):
        for emotion in EMOTION_CLASSES:
            (output_dir / split / emotion).mkdir(parents=True, exist_ok=True)


def preprocess_fer2013(
    csv_path: Path = FER2013_CSV_PATH,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, int]:
    """Parse fer2013.csv and write 48x48 grayscale PNGs into split/emotion directories."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"FER2013 CSV not found at {csv_path}. "
            "Download fer2013.csv and place it in dataset/raw/."
        )

    ensure_processed_dirs(output_dir)
    df = pd.read_csv(csv_path)

    counts = {"train": 0, "validation": 0, "test": 0}
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Exporting FER2013"):
        emotion_id = int(row["emotion"])
        if emotion_id not in FER2013_INT_TO_EMOTION:
            continue

        emotion_name = FER2013_INT_TO_EMOTION[emotion_id]
        split = USAGE_TO_SPLIT.get(str(row.get("Usage", "Training")), "train")

        pixels = np.fromstring(str(row["pixels"]), dtype=np.uint8, sep=" ")
        if pixels.size != IMG_HEIGHT * IMG_WIDTH:
            continue

        img = pixels.reshape((IMG_HEIGHT, IMG_WIDTH))
        out_path = output_dir / split / emotion_name / f"{split}_{idx:06d}.png"
        cv2.imwrite(str(out_path), img)
        counts[split] += 1

    return counts


def preprocess_image_directory(
    raw_dir: Path,
    output_dir: Path = PROCESSED_DATA_DIR,
    validation_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, int]:
    """Convert raw/train and raw/test emotion folders into processed splits."""
    train_dir = raw_dir / "train"
    test_dir = raw_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {train_dir} and {test_dir} directories with emotion subfolders."
        )
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    ensure_processed_dirs(output_dir)
    counts = {"train": 0, "validation": 0, "test": 0}
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for emotion in EMOTION_CLASSES:
        train_emotion_dir = train_dir / emotion
        test_emotion_dir = test_dir / emotion
        if not train_emotion_dir.is_dir():
            raise FileNotFoundError(f"Missing training emotion folder: {train_emotion_dir}")
        if not test_emotion_dir.is_dir():
            raise FileNotFoundError(f"Missing test emotion folder: {test_emotion_dir}")

        train_files = sorted(
            path for path in train_emotion_dir.iterdir()
            if path.is_file() and path.suffix.lower() in image_extensions
        )
        test_files = sorted(
            path for path in test_emotion_dir.iterdir()
            if path.is_file() and path.suffix.lower() in image_extensions
        )
        if len(train_files) < 2:
            raise ValueError(f"Need at least two training images for {emotion}.")
        if not test_files:
            raise ValueError(f"No test images found for {emotion}.")

        train_split, validation_split = train_test_split(
            train_files,
            test_size=validation_ratio,
            random_state=seed,
            shuffle=True,
        )
        for split_name, paths in (
            ("train", train_split),
            ("validation", validation_split),
        ):
            destination = output_dir / split_name / emotion
            destination.mkdir(parents=True, exist_ok=True)
            for source in paths:
                target = destination / f"{split_name}_{emotion}_{source.name}"
                shutil.copy2(source, target)
                counts[split_name] += 1

        test_destination = output_dir / "test" / emotion
        test_destination.mkdir(parents=True, exist_ok=True)
        for source in test_files:
            target = test_destination / f"test_{emotion}_{source.name}"
            shutil.copy2(source, target)
            counts["test"] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess FER2013 dataset into PNGs.")
    parser.add_argument("--csv", type=Path, default=FER2013_CSV_PATH, help="Path to fer2013.csv")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Raw folder containing train/ and test/ emotion directories.",
    )
    parser.add_argument(
        "--out", type=Path, default=PROCESSED_DATA_DIR, help="Output processed directory"
    )
    args = parser.parse_args()

    if args.raw_dir is not None:
        counts = preprocess_image_directory(raw_dir=args.raw_dir, output_dir=args.out)
    else:
        counts = preprocess_fer2013(csv_path=args.csv, output_dir=args.out)
    print(f"Preprocessing complete: {counts}")


if __name__ == "__main__":
    main()
