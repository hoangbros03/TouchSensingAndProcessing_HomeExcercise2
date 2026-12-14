"""Run from the repo root with uv run --with opencv-python-headless python scripts/test_edges.py."""

from pathlib import Path

import cv2
import numpy as np


def main():
    source = Path("material_dataset_split/train/DIGIT1/fabric")
    output = Path("edge_results")
    output.mkdir(exist_ok=True)
    rows = []
    for sample in ("00209", "00225"):
        path = source / f"{sample}_fabric.png"
        original = cv2.imread(str(path))
        if original is None:
            raise OSError(path)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        panels = [original]
        titles = [path.name]
        for low, high in [(5, 15), (10, 30), (20, 60)]:
            edges = cv2.Canny(blurred, low, high, L2gradient=True)
            density = np.count_nonzero(edges) / edges.size
            titles.append(f"{low}/{high}   {density:.2%}")
            print(sample, titles[-1])
            cv2.imwrite(str(output / f"{sample}_{low}_{high}.png"), edges)
            panels.append(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))
        row = np.hstack(panels)
        row = cv2.copyMakeBorder(row, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(45, 37, 32))
        for i, title in enumerate(titles):
            cv2.putText(row, title, (i * original.shape[1] + 12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(output / "comparison.png"), np.vstack(rows))


if __name__ == "__main__":
    main()
