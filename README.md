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
