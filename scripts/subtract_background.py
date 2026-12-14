"""Run with uv run --with opencv-python-headless python scripts/subtract_background.py."""

from pathlib import Path

import cv2
import numpy as np


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(path)
    return image


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def main():
    source = Path("material_dataset_split/train/DIGIT1/fabric")
    background = read(Path("background_results/DIGIT1_train.png"))
    output = Path("subtraction_results")
    output.mkdir(exist_ok=True)
    rows = []
    for sample in ("00209", "00225"):
        image = read(source / f"{sample}_fabric.png")
        residual = image.astype(np.int16) - background.astype(np.int16)
        np.save(output / f"{sample}_signed.npy", residual)  # BGR channel order
        magnitude = np.abs(residual).astype(np.uint8)
        save(output / f"{sample}_absolute.png", magnitude)
        # Map zero change to mid-gray and preserve the direction of color changes.
        enhanced = np.clip(128 + 6 * residual, 0, 255).astype(np.uint8)
        save(output / f"{sample}_centered.png", enhanced)
        row = np.hstack([image, background, magnitude, enhanced])
        row = cv2.copyMakeBorder(row, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(45, 37, 32))
        titles = [sample + "  Original", "Training median", "Absolute difference", "128 + 6 x (I - B)"]
        for i, title in enumerate(titles):
            cv2.putText(row, title, (i * image.shape[1] + 12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    save(output / "comparison.png", np.vstack(rows))


if __name__ == "__main__":
    main()
