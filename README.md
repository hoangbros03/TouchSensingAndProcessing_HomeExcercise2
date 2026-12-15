# TouchSensingAndProcessing_HomeExcercise2

## Development setup

This project uses [uv](https://docs.astral.sh/uv/) for Python and dependency
management.

```bash
# Install uv if it is not already available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the virtual environment and install the project
uv sync

# Run Python inside the managed environment
uv run python
```

Add runtime dependencies with `uv add <package>` and development dependencies
with `uv add --dev <package>`. The generated `uv.lock` file should be committed.

## Split the material dataset

The splitter uses scikit-learn's `train_test_split` twice to create stratified
80/10/10 train/validation/test subsets while preserving the source directory
structure:

```bash
uv run python scripts/split_dataset.py --seed 42
```

Both split steps use the same seed (default `42`). With the same source file
paths and locked dependencies, rerunning with that seed reproduces the same
file assignments.

The output is written to `material_dataset_split/`. To choose another location
or recreate an existing split:

```bash
uv run python scripts/split_dataset.py \
  --output path/to/output \
  --overwrite
```

## Augment the training data

[scripts/augment_data.py](scripts/augment_data.py) creates synthesized
training images at the object level, in four steps:

1. Sample 15% of `material_dataset_split/train`, stratified per sensor
   (DIGIT1, DIGIT2) and material (fabric, metal, plastic, wood). This
   gives 384 source images with the default seed (`--seed 42`).
2. Subtract the per-sensor median background in
   `background_results/` (`DIGIT1_train.png`, `DIGIT2_train.png`), as in
   [scripts/subtract_background.py](scripts/subtract_background.py):
   `enhanced = clip(128 + 6 * (image - background))`.
3. Segment the contact/object region from the enhanced image with
   DINOv2 (`facebook/dinov2-base`, as in
   [experiments/Untitled1.ipynb](experiments/Untitled1.ipynb)): KMeans
   clustering of the patch features, then the dominant centre cluster,
   cleaned with morphology, largest-component selection and hole
   filling. Sources whose mask covers under 2% or over 85% of the
   image are skipped and reported as `SKIP`.
4. Transform only the object residual and reverse step 2:
   `augmented = clip(background + alpha * warped_residual)`. Alpha is
   the warped mask with a Gaussian blur (`--feather`, default sigma
   4 px), so the object border fades smoothly into the background.
   The vacated area shows the clean median background, with no ghost
   of the original object. Originals are never modified.

Each source image produces `--num-aug` copies (default 5). Each copy
uses one transform combination, shuffled per source, so the five
copies cover all five kinds in random order:

| Transform | Change |
|---|---|
| `rotate_shift` | Rotate and move only |
| `flip_rotate_shift` | Mirror (h or v), rotate and move |
| `scale_rotate_shift` | Scale 0.75–1.30×, rotate and move |
| `inverse_rotate_shift` | Residual sign flip (`background - residual`), rotate and move |
| `gain_rotate_shift` | Residual gain 0.60–0.85× or 1.15–1.50×, rotate and move |

Rotation is about the object's own centroid, with `--angle-range`
(default ±40°) and `--shift-range` (default ±0.35 of the image size),
so the object may be pushed partly out of frame.

Run the pilot first (5 source images × 5 copies = 25 synthesized) and
check the panels in `augmented_dataset_pilot/_diagnostics/` before the
full run. The first run downloads the DINOv2 weights and runs on CPU
when no GPU is available.

```bash
# Pilot
uv run --extra models --with opencv-python-headless \
       --with transformers --with scikit-learn \
       python scripts/augment_data.py --max-samples 5 --num-aug 5 \
       --output augmented_dataset_pilot

# Full run: 384 source images x 5 copies = 1920 synthesized
uv run --extra models --with opencv-python-headless \
       --with transformers --with scikit-learn \
       python scripts/augment_data.py --num-aug 5
```

The full run writes to `augmented_dataset/` by default (`--output` to
change it):

```text
augmented_dataset/train/<DIGIT>/<material>/<stem>_aug<0..4>.png
augmented_dataset/_diagnostics/<...>_aug<0..4>_diag.png
augmented_dataset/manifest.csv
```

Each diagnostic panel shows the original, the background-subtracted
image, the DINO mask, the moved mask and the augmented result.
`manifest.csv` records the source, sensor, material, transform and
its parameters (angle, shift, flip, scale, gain, inverse), the mask
coverage before and after the transform, and the feather width for
every synthesized image. The augmented files are additions only:
merge `augmented_dataset/train/` into a training tree, or point a
loader at both trees, to train on them.

## Subtract the background from the whole dataset

[scripts/subtract_dataset.py](scripts/subtract_dataset.py) applies the
mapping from
[scripts/subtract_background.py](scripts/subtract_background.py) to
every image in `material_dataset_split/`:

```text
enhanced = clip(128 + 6 * (image - background), 0, 255)
```

Zero change maps to mid-gray and the direction of colour changes is
preserved. The background is the per-sensor training median
(`background_results/DIGIT1_train.png` and `DIGIT2_train.png`, see
[scripts/median_background.py](scripts/median_background.py)); the
same two backgrounds are used for train, validation and test, so no
validation or test information leaks into them.

```bash
uv run --with opencv-python-headless python scripts/subtract_dataset.py
# Rebuild an existing output:
uv run --with opencv-python-headless python scripts/subtract_dataset.py --overwrite
```

The output is written to `material_dataset_subtracted/` with the same
layout and file names as the source (2560 train, 320 validation and
320 test images), so it is a drop-in `--data` root for
[scripts/train.py](scripts/train.py). Train on it *without*
`--backgrounds`, because the images are already subtracted; passing
`--backgrounds` would subtract a second time and with a different
gain:

```bash
uv run --extra models python scripts/train.py --model cnn --data material_dataset_subtracted --epochs 10
```

## How to train

End-to-end flow, all run from the repository root:

1. Split the dataset once (see [Split the material
   dataset](#split-the-material-dataset)).
2. Optionally prepare a data variant (see [Augment the training
   data](#augment-the-training-data) or [Subtract the background from
   the whole dataset](#subtract-the-background-from-the-whole-dataset)).
3. Train with [scripts/train.py](scripts/train.py).

### 1. Pick the model and data

Basic training on the raw split:

```bash
# Small CNN baseline
uv run --extra models python scripts/train.py --model cnn --epochs 10

# Sparsh-DINO with a frozen encoder and a trainable two-layer head
uv run --extra models python scripts/train.py --model sparsh --backgrounds background_results --epochs 10
```

Which `--data` root to pass depends on the preprocessing you want:

| Data | Command | Note |
|---|---|---|
| Raw RGB | `--data material_dataset_split` (default) | Add `--backgrounds background_results` to subtract on the fly with gain 1 |
| Pre-subtracted | `--data material_dataset_subtracted` | Never combine with `--backgrounds`; that would subtract twice |
| Raw + augmented | `--data material_dataset_split --backgrounds background_results --augment-train augmented_dataset` | Augmented files train alongside the base set (train split only); both are raw-space so the domain matches |

`--augment-train` takes the augmented root or its `train/` folder and
adds those images to the train split only; the run prints the base +
augmented counts. Augmented PNGs are raw-space, so pair them with raw
`--data` (plus `--backgrounds`), or pre-subtract them first — never mix
them straight into `material_dataset_subtracted/`.

Both sensors share the same four material labels
(fabric, metal, plastic, wood). The test split stays untouched.

### 2. Tune the run

Defaults are Adam, learning rate 0.001 and batch size 32. Images are
resized to 96×96 for CNN or 224×224 for Sparsh/DINOv2, scaled to
[0, 1] and normalized with the ImageNet mean/std the encoders expect:

```bash
uv run --extra models python scripts/train.py --model cnn --epochs 20 \
  --lr 0.0005 --batch-size 64 --size 96 --num-workers 4
```

`--size` must be at least 8, and divisible by 16 for Sparsh.

Runs are reproducible by default: `--seed` (default `42`) seeds Python,
NumPy, Torch and the data shuffling, and deterministic cuDNN/algorithm
choices are on. Rerunning the same command and seed gives bit-identical
weights. Pass `--no-deterministic` to allow faster nondeterministic
ops. On GPU, also launch with `PYTHONHASHSEED=<seed>` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` set for bit-identical results.

### 3. Read the output

Each epoch shows training and validation progress, loss and accuracy.
The best validation checkpoint overwrites `checkpoints/cnn_best.pt` or
`checkpoints/sparsh_best.pt` on each run. Use `--output` to choose another
file. The checkpoint contains the full CNN or just the Sparsh head under
`state_dict`, plus the seed and settings used.

### Sparsh notes

On first use, Sparsh downloads and caches the official
[facebook/sparsh-dino-base](https://huggingface.co/facebook/sparsh-dino-base)
weights. Only the two-layer head trains. For offline use, pass
`--encoder /path/to/dino_vitbase.safetensors`. Local TorchScript exports
are also supported. Each still image is duplicated for the two-frame input.
The optional `--backgrounds` directory should contain `DIGIT1_train.png`
and `DIGIT2_train.png` computed from the same training split. Omit this
argument to use raw RGB images. Use the same preprocessing at inference.
Reuse the same frozen encoder for Sparsh inference.

### Kaggle

Put the updated `models.py` and `train.py` together in the working directory.
Enable GPU and Internet for the first download. Set `DATA_PATH` to the
directory containing `train` and `val`. Use Kaggle's existing GPU PyTorch.

```python
%pip install -q huggingface_hub safetensors
!python train.py --model sparsh --data "{DATA_PATH}" --epochs 20 --batch-size 16
```
