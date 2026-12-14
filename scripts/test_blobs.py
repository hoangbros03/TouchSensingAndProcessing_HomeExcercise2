"""Run with uv run --with opencv-python-headless --with scikit-image python scripts/test_blobs.py."""

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace
from skimage.feature import peak_local_max


def responses(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = 3
    smooth = gaussian_filter(gray, sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return {
        "DoG": smooth - gaussian_filter(gray, sigma * 1.6),
        "LoG": -sigma**2 * gaussian_laplace(gray, sigma),
        "White top-hat": cv2.morphologyEx(
            gaussian_filter(gray, 1), cv2.MORPH_TOPHAT, kernel
        ),
    }


def main():
    source = Path("material_dataset_split/train/DIGIT1/fabric")
    output = Path("blob_results")
    output.mkdir(exist_ok=True)
    samples = {}
    for sample in ("00209", "00225"):
        path = source / f"{sample}_fabric.png"
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(path)
        samples[sample] = image, responses(image)

    # Share a cutoff across both frames for each method's response range.
    thresholds = {
        name: np.percentile([maps[name] for _, maps in samples.values()], 97)
        for name in samples["00209"][1]
    }
    rows, records = [], []
    for sample, (image, maps) in samples.items():
        panels = [image]
        titles = [sample + "  Original"]
        for name, response in maps.items():
            cutoff = thresholds[name]
            peaks = peak_local_max(response, min_distance=7, threshold_abs=cutoff,
                                   exclude_border=8, p_norm=2)
            panel = image.copy()
            for y, x in peaks:
                cv2.circle(panel, (int(x), int(y)), 4, (0, 245, 255), 1, cv2.LINE_AA)
                records.append((sample, name, x, y, response[y, x], cutoff))
            panels.append(panel)
            titles.append(f"{name}   {len(peaks)} peaks")
            print(sample, titles[-1])
        row = cv2.copyMakeBorder(np.hstack(panels), 36, 0, 0, 0,
                                 cv2.BORDER_CONSTANT, value=(45, 37, 32))
        for i, title in enumerate(titles):
            cv2.putText(row, title, (i * image.shape[1] + 12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(output / "comparison.png"), np.vstack(rows))
    with (output / "peaks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "method", "x", "y", "response", "threshold"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
