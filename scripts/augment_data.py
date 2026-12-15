"""Object-level augmentation for the DIGIT material dataset.

Pipeline (per sampled image):
  1. Sample 15% of ``material_dataset_split/train``, stratified per
     (sensor, material) so every class keeps its share.
  2. Subtract the per-sensor median background exactly as in
     ``scripts/subtract_background.py``:
         residual = I - B                       (signed)
         enhanced = clip(128 + 6 * residual)    (what DINO sees)
  3. Segment the contact/object region from ``enhanced`` with DINOv2,
     as in ``experiments/Untitled1.ipynb`` (cells 9-13): patch features
     -> KMeans(n=3) -> dominant cluster in the image centre ->
     morphology + largest component + hole filling + smoothing.
  4. Make --num-aug (default 5) synthesized copies per sampled image.
     Each copy picks one transform combination (see TRANSFORMS below);
     the five combinations are shuffled per source image, so the five
     copies cover all five kinds, in random order:
         rotate_shift          rotate + translate only
         flip_rotate_shift     mirror (h or v) + rotate + translate
         scale_rotate_shift    scale 0.75-1.30x + rotate + translate
         inverse_rotate_shift  residual sign flip (B - R, i.e. colours
                               deviate the opposite way from the
                               background) + rotate + translate
         gain_rotate_shift     residual gain 0.6-0.85x or 1.15-1.50x
                               + rotate + translate
     Rotation is about the object's own centroid; the object may be
     pushed partly out of frame. Then reverse step 2:
         augmented = clip(B + alpha * warped_residual)
     Alpha is the warped mask Gaussian-blurred (--feather, default
     sigma 4 px), so the object border fades smoothly into the
     background instead of ending at a hard rim. Far outside the mask
     the result is exactly the median background, so the vacated area
     shows no ghost of the original object.

Run the pilot (5 source images x 5 copies = 25 synthesized) from the
repo root:

    uv run --extra models --with opencv-python-headless \
           --with transformers --with scikit-learn \
           python scripts/augment_data.py --max-samples 5 --num-aug 5

Run the full 15% afterwards (same command without --max-samples;
384 source images x 5 copies = 1920 synthesized).
Outputs land in ``augmented_dataset/`` by default:

    augmented_dataset/train/<DIGIT>/<material>/<stem>_aug<0..4>.png
    augmented_dataset/_diagnostics/<...>_aug<0..4>_diag.png
    augmented_dataset/manifest.csv                  (provenance)

The augmented files are additions only; copy/merge ``train/`` into a
training tree (or point a loader at both) to use them. Originals are
never modified.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SENSORS = ("DIGIT1", "DIGIT2")
MATERIALS = ("fabric", "metal", "plastic", "wood")
DINO_ID = "facebook/dinov2-base"
GAIN = 6  # same gain as scripts/subtract_background.py


# ---------------------------------------------------------------- io helpers
def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


# ------------------------------------------------------- background (step 2)
def subtract_background(image: np.ndarray, background: np.ndarray):
    """Return (signed residual float32, enhanced uint8) as in subtract_background.py."""
    residual = image.astype(np.int16) - background.astype(np.int16)
    enhanced = np.clip(128 + GAIN * residual, 0, 255).astype(np.uint8)
    return residual.astype(np.float32), enhanced


# ------------------------------------------------------------- DINO (step 3)
class DinoSegmenter:
    """DINOv2 KMeans segmentation, ported from experiments/Untitled1.ipynb."""

    def __init__(self, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(DINO_ID)
        self.model = AutoModel.from_pretrained(DINO_ID).to(device).eval()

    def clusters(self, enhanced_bgr: np.ndarray) -> np.ndarray:
        """Cluster-id image at full resolution (notebook: segment_dinov2)."""
        import torch.nn.functional as F
        from PIL import Image
        from sklearn.cluster import KMeans

        h, w = enhanced_bgr.shape[:2]
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        # Notebook target size; both dims divisible by the 14px patch size.
        resized = cv2.resize(rgb, (420, 560), interpolation=cv2.INTER_CUBIC)
        inputs = self.processor(images=Image.fromarray(resized), do_resize=False,
                                do_center_crop=False, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            features = self.model(**inputs).last_hidden_state[0, 1:, :]
        features = F.normalize(features, dim=-1).cpu().numpy()
        grid_h, grid_w = 560 // 14, 420 // 14
        labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(features)
        clusters = labels.reshape(grid_h, grid_w).astype(np.uint8)
        return cv2.resize(clusters, (w, h), interpolation=cv2.INTER_NEAREST)

    def segment(self, enhanced_bgr: np.ndarray) -> np.ndarray:
        """Boolean object mask (notebook: extract_contact_region)."""
        clusters = self.clusters(enhanced_bgr)
        h, w = clusters.shape
        centre = clusters[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
        object_cluster = int(np.bincount(centre.ravel(), minlength=3).argmax())
        mask = (clusters == object_cluster).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if num > 1:
            mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        mask = fill_holes(mask)
        smooth = cv2.GaussianBlur(mask.astype(np.float32), (21, 21), 5)
        return smooth > 0.5


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """binary_fill_holes equivalent via flood-fill from the border (no scipy)."""
    flood = (1 - mask).copy()
    ff_mask = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 2)
    return np.where(flood == 2, mask, 1).astype(np.uint8)


# --------------------------------------------------------- transform (step 4)
TRANSFORMS = (
    "rotate_shift",
    "flip_rotate_shift",
    "scale_rotate_shift",
    "inverse_rotate_shift",
    "gain_rotate_shift",
)


def choose_transforms(rng: np.random.Generator, num_aug: int) -> list[str]:
    """One combination per copy; shuffled rounds of TRANSFORMS.

    With num_aug == len(TRANSFORMS) every kind is used exactly once,
    in a random (seeded) order that differs per source image.
    """
    chosen: list[str] = []
    while len(chosen) < num_aug:
        chosen.extend(str(name) for name in rng.permutation(TRANSFORMS))
    return chosen[:num_aug]


def transform_object(residual: np.ndarray, mask: np.ndarray, angle: float,
                     dx: float, dy: float, scale: float = 1.0,
                     flip: str = "", inverse: bool = False,
                     gain: float = 1.0):
    """Apply one combination to the object residual, about its centroid.

    The affine part is centre -> flip -> scale -> rotate -> translate,
    built as one matrix so mask and residual stay aligned. ``inverse``
    flips the residual sign and ``gain`` scales it before warping.
    Returns (warped residual, warped mask). The residual is not clipped
    to the hard mask here; ``recomposite`` feathers it into the background.
    """
    h, w = mask.shape
    moments = cv2.moments(mask.astype(np.uint8))
    if moments["m00"] == 0:
        raise ValueError("Empty mask")
    centre = np.array([moments["m10"] / moments["m00"],
                       moments["m01"] / moments["m00"]])
    theta = np.deg2rad(angle)
    rotate = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta), np.cos(theta)]])
    mirror = np.diag([-1.0 if "h" in flip else 1.0,
                      -1.0 if "v" in flip else 1.0])
    linear = rotate @ (scale * mirror)
    matrix = np.hstack([linear, (centre - linear @ centre
                                 + np.array([dx, dy]))[:, None]]).astype(np.float64)
    obj_residual = np.where(mask[..., None], residual, 0.0).astype(np.float32)
    if inverse:
        obj_residual = -obj_residual
    if gain != 1.0:
        obj_residual = obj_residual * np.float32(gain)
    warped_residual = cv2.warpAffine(obj_residual, matrix, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_mask = cv2.warpAffine(mask.astype(np.uint8), matrix, (w, h),
                                 flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return warped_residual, warped_mask


def recomposite(background: np.ndarray, warped_residual: np.ndarray,
                warped_mask: np.ndarray, feather: float) -> np.ndarray:
    """Reverse of subtract_background, with a feathered object border.

    augmented = B + alpha * warped_residual, where alpha is the warped
    mask blurred by ``feather`` (Gaussian sigma, pixels). Alpha is 1 in
    the object interior, 0 far outside, and ramps smoothly across the
    border, so the object fades into the background instead of ending
    at a hard, sharp rim. ``feather=0`` keeps the old hard border.
    """
    if feather > 0:
        alpha = cv2.GaussianBlur(warped_mask.astype(np.float32), (0, 0),
                                 sigmaX=feather)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    else:
        alpha = warped_mask.astype(np.float32)[..., None]
    blended = background.astype(np.float32) + alpha * warped_residual
    return np.clip(blended, 0, 255).astype(np.uint8)


def diagnostic(original, enhanced, mask, warped_mask, augmented):
    """One-row panel: original | enhanced | mask | warped mask | augmented."""
    def overlay(image, m, colour):
        out = image.copy()
        out[m] = (0.6 * image[m] + 0.4 * np.array(colour)).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
        return out

    panels = [original, enhanced, overlay(original, mask, (0, 255, 0)),
              overlay(original, warped_mask, (0, 165, 255)), augmented]
    row = np.hstack(panels)
    row = cv2.copyMakeBorder(row, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(45, 37, 32))
    labels = ["Original", "128+6(I-B)", "DINO mask", "Moved mask", "Augmented"]
    for i, text in enumerate(labels):
        cv2.putText(row, text, (i * original.shape[1] + 8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return row


# -------------------------------------------------------------------- sampling
def stratified_sample(train_root: Path, fraction: float, rng: np.random.Generator):
    """15% per (sensor, material) group; returns shuffled list of paths."""
    chosen = []
    for sensor in SENSORS:
        for material in MATERIALS:
            paths = sorted((train_root / sensor / material).glob("*.png"))
            if not paths:
                raise FileNotFoundError(f"No PNGs in {train_root / sensor / material}")
            k = max(1, int(round(fraction * len(paths))))
            idx = rng.choice(len(paths), size=k, replace=False)
            chosen.extend(paths[i] for i in sorted(idx))
            print(f"sample {sensor}/{material}: {k}/{len(paths)}")
    rng.shuffle(chosen)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-root", type=Path,
                        default=Path("material_dataset_split/train"))
    parser.add_argument("--backgrounds", type=Path, default=Path("background_results"),
                        help="Folder with DIGIT1_train.png / DIGIT2_train.png")
    parser.add_argument("--output", type=Path, default=Path("augmented_dataset"))
    parser.add_argument("--fraction", type=float, default=0.25,
                        help="Fraction of train to sample per class (default 0.15)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap processed source images (pilot: 5)")
    parser.add_argument("--num-aug", type=int, default=5,
                        help="Synthesized copies per source image (default 5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--angle-range", type=float, default=90.0,
                        help="Rotation sampled from +/- this many degrees")
    parser.add_argument("--shift-range", type=float, default=0.35,
                        help="Max translation as a fraction of image width/height")
    parser.add_argument("--feather", type=float, default=4.0,
                        help="Border feather width (Gaussian sigma, px; 0 = hard border)")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    if args.feather < 0:
        parser.error("--feather must be >= 0")
    if args.num_aug < 1:
        parser.error("--num-aug must be >= 1")

    rng = np.random.default_rng(args.seed)
    backgrounds = {s: read(args.backgrounds / f"{s}_train.png") for s in SENSORS}
    paths = stratified_sample(args.train_root, args.fraction, rng)
    if args.max_samples is not None:
        paths = paths[:args.max_samples]
    print(f"processing {len(paths)} sample(s)")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"DINOv2 ({DINO_ID}) on {device}; first run downloads the weights")
    segmenter = DinoSegmenter(device)

    rows, skipped, sources_done = [], 0, 0
    for path in tqdm(paths, desc="augmenting"):
        sensor, material = path.parent.parent.name, path.parent.name
        image = read(path)
        background = backgrounds[sensor]
        if image.shape != background.shape:
            tqdm.write(f"SKIP {path}: shape {image.shape} != background {background.shape}")
            skipped += 1
            continue
        residual, enhanced = subtract_background(image, background)
        mask = segmenter.segment(enhanced)
        coverage = float(mask.mean())
        if not 0.02 <= coverage <= 0.85:
            tqdm.write(f"SKIP {path}: implausible mask coverage {coverage:.1%}")
            skipped += 1
            continue

        sources_done += 1
        h, w = mask.shape
        for aug_index, combo in enumerate(choose_transforms(rng, args.num_aug)):
            angle = float(rng.uniform(-args.angle_range, args.angle_range))
            dx = float(rng.uniform(-args.shift_range, args.shift_range) * w)
            dy = float(rng.uniform(-args.shift_range, args.shift_range) * h)
            scale, flip, inverse, gain = 1.0, "", False, 1.0
            if combo == "flip_rotate_shift":
                flip = str(rng.choice(["h", "v"]))
            elif combo == "scale_rotate_shift":
                scale = float(rng.uniform(0.75, 1.30))
            elif combo == "inverse_rotate_shift":
                inverse = True
            elif combo == "gain_rotate_shift":
                gain = float(rng.uniform(0.6, 0.85) if rng.random() < 0.5
                             else rng.uniform(1.15, 1.50))
            warped_residual, warped_mask = transform_object(
                residual, mask, angle, dx, dy, scale=scale, flip=flip,
                inverse=inverse, gain=gain)
            # Reverse of subtract_background, feathering the border into B.
            augmented = recomposite(background, warped_residual, warped_mask,
                                    args.feather)

            suffix = f"aug{aug_index}"
            out_path = (args.output / "train" / sensor / material
                        / f"{path.stem}_{suffix}.png")
            save(out_path, augmented)
            diag = diagnostic(image, enhanced, mask, warped_mask, augmented)
            save(args.output / "_diagnostics"
                 / f"{sensor}_{path.stem}_{suffix}_diag.png", diag)
            rows.append({
                "source": str(path), "output": str(out_path), "sensor": sensor,
                "material": material, "aug_index": aug_index,
                "transform": combo, "angle_deg": f"{angle:.1f}",
                "dx_px": f"{dx:.0f}", "dy_px": f"{dy:.0f}",
                "flip": flip or "-", "scale": f"{scale:.2f}",
                "inverse": str(inverse).lower(), "gain": f"{gain:.2f}",
                "mask_coverage": f"{coverage:.3f}",
                "warped_coverage": f"{float(warped_mask.mean()):.3f}",
                "feather_px": f"{args.feather:.1f}",
            })
            tqdm.write(f"OK {sensor}/{path.name} {suffix} [{combo}] "
                       f"angle={angle:+.0f} dx={dx:+.0f} dy={dy:+.0f} "
                       f"scale={scale:.2f} flip={flip or '-'} gain={gain:.2f} "
                       f"inverse={inverse} "
                       f"coverage {coverage:.0%}->{float(warped_mask.mean()):.0%}")

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "source", "output", "sensor", "material", "aug_index", "transform",
            "angle_deg", "dx_px", "dy_px", "flip", "scale", "inverse", "gain",
            "mask_coverage", "warped_coverage", "feather_px"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"done: {len(rows)} augmented from {sources_done} source(s), "
          f"{skipped} skipped -> {args.output}")
    print("check the panels in", args.output / "_diagnostics", "before the full run")


if __name__ == "__main__":
    main()
