"""Subtract the median background from the whole split dataset.

Applies the same mapping as ``scripts/subtract_background.py`` to every
PNG under the source tree:

    residual = image - background                     (signed)
    enhanced = clip(128 + 6 * residual, 0, 255)       (saved output)

Zero change maps to mid-gray and the direction of colour changes is
preserved. The background is the per-sensor *training* median
(``background_results/DIGIT1_train.png`` / ``DIGIT2_train.png``, see
``scripts/median_background.py``); the same two backgrounds are used
for train, val and test, so no val/test information leaks into them.

The output keeps the exact source layout, so it is a drop-in ``--data``
root for ``scripts/train.py``:

    material_dataset_subtracted/
        train/<DIGIT1|DIGIT2>/<fabric|metal|plastic|wood>/*.png
        val/...
        test/...

Train on it *without* ``--backgrounds`` (the images are already
background-subtracted; passing it would subtract a second time, and
with a different gain):

    uv run --extra models python scripts/train.py \
        --model cnn --data material_dataset_subtracted --epochs 10

The source can also be the output of ``scripts/augment_data.py``:
files under metadata directories (``_diagnostics/``, or anything
starting with ``_``) are skipped, so only the dataset images under
``train/<DIGIT>/<material>/`` are subtracted:

    uv run --with opencv-python-headless python scripts/subtract_dataset.py \
        --source augmented_dataset --output augmented_dataset_subtracted

Run this script from the repo root:

    uv run --with opencv-python-headless python scripts/subtract_dataset.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

SENSORS = ("DIGIT1", "DIGIT2")
SPLITS = ("train", "val", "test")
GAIN = 6  # same gain as scripts/subtract_background.py


def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def subtract(image: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Map zero change to mid-gray and preserve the direction of changes."""
    residual = image.astype(np.int16) - background.astype(np.int16)
    return np.clip(128 + GAIN * residual, 0, 255).astype(np.uint8)


def sensor_of(relative: Path) -> str:
    for part in relative.parts:
        if part in SENSORS:
            return part
    raise ValueError(f"No sensor ({'/'.join(SENSORS)}) in path: {relative}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("material_dataset_split"),
                        help="Split dataset root (default: material_dataset_split).")
    parser.add_argument("--backgrounds", type=Path, default=Path("background_results"),
                        help="Folder with DIGIT1_train.png and DIGIT2_train.png "
                             "(default: background_results).")
    parser.add_argument("--output", type=Path,
                        default=Path("material_dataset_subtracted"),
                        help="Output root (default: material_dataset_subtracted).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete an existing output directory before writing.")
    return parser.parse_args()


def is_metadata(relative: Path) -> bool:
    """True for non-dataset byproducts (``_diagnostics/``, or anything
    starting with ``_``) such as the panels ``augment_data.py`` writes
    next to its ``train/`` tree."""
    return any(part.startswith("_") for part in relative.parts)


def subtract_dataset(source: Path, backgrounds_dir: Path,
                     output: Path, overwrite: bool = False
                     ) -> tuple[dict[str, int], int]:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if source == output:
        raise ValueError("Source and output directories must be different.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output}. "
                "Use --overwrite to replace it.")
        shutil.rmtree(output)

    backgrounds = {}
    for sensor in SENSORS:
        path = backgrounds_dir / f"{sensor}_train.png"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing background {path}. "
                "Run scripts/median_background.py first.")
        backgrounds[sensor] = read(path)

    files = sorted(source.rglob("*.png"))
    if not files:
        raise ValueError(f"No PNG files found in source dataset: {source}")

    counts: dict[str, int] = {}
    skipped = 0
    for path in files:
        relative = path.relative_to(source)
        if is_metadata(relative):
            skipped += 1
            continue
        background = backgrounds[sensor_of(relative)]
        image = read(path)
        if image.shape != background.shape:
            raise ValueError(
                f"Image shape {image.shape} != background shape "
                f"{background.shape} at {path}")
        save(output / relative, subtract(image, background))
        split = relative.parts[0] if relative.parts else "?"
        counts[split] = counts.get(split, 0) + 1
    return counts, skipped


def main() -> None:
    args = parse_args()
    counts, skipped = subtract_dataset(args.source, args.backgrounds,
                                       args.output, args.overwrite)
    total = sum(counts.values())
    print(f"Created {total} files in {args.output.resolve()}")
    for split in SPLITS:
        if split in counts:
            print(f"  {split}: {counts[split]} files")
    if skipped:
        print(f"  skipped: {skipped} metadata file(s)")
    for split in sorted(set(counts) - set(SPLITS)):
        print(f"  {split}: {counts[split]} files")
    print("Train with: uv run --extra models python scripts/train.py "
          f"--model cnn --data {args.output} --epochs 10  (no --backgrounds)")


if __name__ == "__main__":
    main()
