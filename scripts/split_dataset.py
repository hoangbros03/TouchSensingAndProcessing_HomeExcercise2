"""Split an image dataset into stratified train, validation, and test sets."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("material_dataset"),
        help="Source dataset directory (default: material_dataset).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("material_dataset_split"),
        help="Output directory (default: material_dataset_split).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before writing the split.",
    )
    return parser.parse_args()


def split_dataset(
    source: Path, output: Path, seed: int, overwrite: bool = False
) -> dict[str, int]:
    source = source.resolve()
    output = output.resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if source == output:
        raise ValueError("Source and output directories must be different.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output}. Use --overwrite to replace it."
            )
        shutil.rmtree(output)

    files = sorted(path for path in source.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"No files found in source dataset: {source}")

    # The class is the source's relative parent directory, e.g. DIGIT1/wood.
    labels = [path.relative_to(source).parent.as_posix() for path in files]

    train_val_files, test_files, train_val_labels, _ = train_test_split(
        files,
        labels,
        test_size=0.10,
        random_state=seed,
        stratify=labels,
    )
    train_files, val_files = train_test_split(
        train_val_files,
        test_size=1 / 9,
        random_state=seed,
        stratify=train_val_labels,
    )

    split_files = {
        "train": train_files,
        "val": val_files,
        "test": test_files,
    }
    for split_name, split_paths in split_files.items():
        for source_path in split_paths:
            destination = output / split_name / source_path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)

    return {split_name: len(split_paths) for split_name, split_paths in split_files.items()}


def main() -> None:
    args = parse_args()
    counts = split_dataset(args.source, args.output, args.seed, args.overwrite)
    total = sum(counts.values())
    print(f"Created {total} files in {args.output.resolve()} (seed={args.seed})")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name}: {counts[split_name]} files")


if __name__ == "__main__":
    main()
