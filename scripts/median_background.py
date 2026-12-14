"""Run from the repo root with uv run --with opencv-python-headless python scripts/median_background.py."""

from pathlib import Path

import cv2
import numpy as np


def median_background(paths):
    if not paths:
        raise ValueError("No PNG files found")
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(path)
        if i == 0:
            stack = np.empty((len(paths), *image.shape), dtype=np.uint8)
        elif image.shape != stack.shape[1:]:
            raise ValueError(f"Inconsistent image size at {path}")
        stack[i] = image

    # Place samples on the last axis in small batches for fast in-place selection.
    result = np.empty(stack.shape[1:], dtype=np.uint8)
    for start in range(0, len(result), 16):
        rows = slice(start, start + 16)
        batch = np.ascontiguousarray(np.moveaxis(stack[:, rows], 0, -1))
        result[rows] = np.rint(np.median(batch, axis=-1, overwrite_input=True))
    return result


def main():
    output = Path("background_results")
    output.mkdir(exist_ok=True)
    previews = []
    for sensor in ("DIGIT1", "DIGIT2"):
        panels = []
        for scope, root in (("all", Path("material_dataset")),
                            ("train", Path("material_dataset_split/train"))):
            paths = sorted((root / sensor).rglob("*.png"))
            background = median_background(paths)
            dest = output / f"{sensor}_{scope}.png"
            if not cv2.imwrite(str(dest), background):
                raise OSError(dest)
            print(dest, len(paths), flush=True)
            panel = cv2.copyMakeBorder(background, 34, 0, 0, 0, cv2.BORDER_CONSTANT,
                                       value=(45, 37, 32))
            cv2.putText(panel, f"{sensor}  {scope} ({len(paths)})", (10, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
        previews.append(np.hstack(panels))
    if not cv2.imwrite(str(output / "comparison.png"), np.vstack(previews)):
        raise OSError("Could not save preview")


if __name__ == "__main__":
    main()
