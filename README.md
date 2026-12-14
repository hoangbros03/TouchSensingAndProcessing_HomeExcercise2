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

## Train a material classifier

Run from the repository root after splitting the dataset.

```bash
uv run --extra models python scripts/train.py --model cnn --epochs 10
uv run --extra models python scripts/train.py --model sparsh --backgrounds background_results --epochs 10
```

Each epoch shows training and validation progress, loss and accuracy. Both
sensors share the same four material labels. The test split stays untouched.
Defaults are Adam, learning rate 0.001 and batch size 32. Override them with
`--lr` and `--batch-size`. Images are resized to 96×96 for CNN or 224×224
for Sparsh (override with `--size`).

On first use, Sparsh downloads and caches the official
[facebook/sparsh-dino-base](https://huggingface.co/facebook/sparsh-dino-base)
weights. Only the two-layer head trains. For offline use, pass
`--encoder /path/to/dino_vitbase.safetensors`. Local TorchScript exports
are also supported. Each still image is duplicated for the two-frame input.
The optional `--backgrounds` directory should contain `DIGIT1_train.png`
and `DIGIT2_train.png` computed from the same training split. Omit this
argument to use raw RGB images. Use the same preprocessing at inference.

### Kaggle

Put the updated `models.py` and `train.py` together in the working directory.
Enable GPU and Internet for the first download. Set `DATA_PATH` to the
directory containing `train` and `val`. Use Kaggle's existing GPU PyTorch.

```python
%pip install -q huggingface_hub safetensors
!python train.py --model sparsh --data "{DATA_PATH}" --epochs 20 --batch-size 16
```

The best validation checkpoint overwrites `checkpoints/cnn_best.pt` or
`checkpoints/sparsh_best.pt` on each run. Use `--output` to choose another
file. The checkpoint contains the full CNN or just the Sparsh head under
`state_dict`. Reuse the same frozen encoder for Sparsh inference.
