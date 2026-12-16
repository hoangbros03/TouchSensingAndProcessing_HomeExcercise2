"""Train a material classifier on the existing DIGIT train/val split."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import MATERIALS, DinoV2Classifier, MaterialCNN, SparshClassifier


def seed_everything(seed: int, deterministic: bool = True) -> torch.Generator:
    """Seed Python, NumPy and Torch RNGs; optionally force deterministic ops.

    Returns a Torch generator for the training DataLoader so shuffling is
    seeded too. For bit-identical GPU runs also launch with
    ``PYTHONHASHSEED=<seed> CUBLAS_WORKSPACE_CONFIG=:4096:8`` set, since
    those must be fixed before the process starts.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)  # takes effect in child processes
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed NumPy/random in each DataLoader worker from the Torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def random_block_mask(pixels, low=0.25, high=0.50, fill=0.0):
    """Zero one random rectangle covering ``uniform(low, high)`` of the area.

    Takes a CHW float tensor (fresh per sample, modified in place) and
    returns it. Uses the ``random`` module so ``seed_worker`` keeps it
    reproducible. With normalization on, ``fill=0.0`` is the ImageNet mean.
    """
    _, height, width = pixels.shape
    area = random.uniform(low, high) * height * width
    aspect = random.uniform(0.3, 1 / 0.3)
    box_h = min(height, int(round((area * aspect) ** 0.5)))
    box_w = min(width, max(1, int(round(area / box_h))))
    top = random.randint(0, height - box_h)
    left = random.randint(0, width - box_w)
    pixels[:, top:top + box_h, left:left + box_w] = fill
    return pixels


class MaterialDataset(Dataset):
    def __init__(self, root, size, backgrounds=None, extra_roots=None, normalize=True,
                 mask_prob=0.0, mask_range=(0.25, 0.50)):
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1) if normalize else None
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1) if normalize else None
        self.mask_prob = mask_prob
        self.mask_range = tuple(mask_range)
        self.backgrounds = {}
        if backgrounds:
            for sensor in ("DIGIT1", "DIGIT2"):
                with Image.open(backgrounds / f"{sensor}_train.png") as bg:
                    self.backgrounds[sensor] = np.array(bg.convert("RGB"), dtype=np.int16)
        self.size = size
        self.samples = []
        self.n_base = 0
        self.n_extra = 0
        extra_roots = list(extra_roots or [])
        for label, material in enumerate(MATERIALS):
            base = sorted(root.glob(f"*/{material}/*.png"))
            extra = [p for extra_root in extra_roots
                     for p in sorted(extra_root.glob(f"*/{material}/*.png"))]
            if not base and not extra:
                raise FileNotFoundError(f"No PNGs for {material} under {root}")
            self.samples.extend((path, label) for path in base)
            self.samples.extend((path, label) for path in extra)
            self.n_base += len(base)
            self.n_extra += len(extra)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if self.backgrounds:
                residual = np.asarray(rgb) - self.backgrounds[path.parent.parent.name]
                rgb = Image.fromarray(np.clip(residual + 128, 0, 255).astype(np.uint8))
            rgb = rgb.resize((self.size, self.size))
            pixels = torch.from_numpy(np.array(rgb))
        pixels = pixels.permute(2, 0, 1).float() / 255
        if self.mean is not None:
            pixels = (pixels - self.mean) / self.std
        if self.mask_prob > 0 and random.random() < self.mask_prob:
            pixels = random_block_mask(pixels, *self.mask_range)
        return pixels, label


def run_epoch(model, loader, device, description, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training), tqdm(loader, desc=description) as bar:
        for images, labels in bar:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            count += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            bar.set_postfix(loss=f"{total_loss/count:.4f}", acc=f"{correct/count:.2%}")
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "sparsh", "sparsh_nofreeze",
                                              "dinov2", "dinov2_nofreeze"], default="cnn")
    parser.add_argument("--encoder", type=Path, help="Optional local .safetensors, model dir, or TorchScript encoder")
    parser.add_argument("--backgrounds", type=Path, help="Folder of DIGIT1_train.png and DIGIT2_train.png")
    parser.add_argument("--data", type=Path, default=Path("material_dataset_split"))
    parser.add_argument("--augment-train", type=Path, default=None,
                        help="Optional folder of augmented train images "
                             "(augmented_dataset/train, or the augmented_dataset root). "
                             "Added to the train split only; must match the base pixel domain "
                             "(raw-space, like material_dataset_split, unless pre-subtracted)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--size", type=int, help="Square image width (CNN 96, Sparsh/DINOv2 224)")
    parser.add_argument("--output", type=Path, help="Best checkpoint path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (default 0)")
    parser.add_argument("--no-deterministic", action="store_true",
                        help="Allow nondeterministic cuDNN/algorithm choices (faster, not reproducible)")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Skip ImageNet mean/std normalization (keep pixels in [0, 1])")
    parser.add_argument("--mask-prob", type=float, default=0.0,
                        help="Per-image probability of zeroing one random block "
                             "(train split only, default 0 = off)")
    parser.add_argument("--mask-range", type=float, nargs=2, default=(0.25, 0.50),
                        metavar=("LOW", "HIGH"),
                        help="Masked area as a fraction of the image, sampled "
                             "uniformly (default 0.25 0.50)")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    if not 0.0 <= args.mask_prob <= 1.0:
        parser.error("--mask-prob must be in [0, 1]")
    low, high = args.mask_range
    if not 0.0 <= low <= high <= 1.0:
        parser.error("--mask-range needs 0 <= LOW <= HIGH <= 1")
    if args.encoder and not args.encoder.exists():
        parser.error("--encoder path does not exist")

    deterministic = not args.no_deterministic
    loader_generator = seed_everything(args.seed, deterministic)
    print(f"Seed {args.seed} | deterministic={deterministic}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = args.size if args.size is not None else (96 if args.model == "cnn" else 224)
    if size < 8:
        parser.error("--size must be at least 8")
    is_sparsh = args.model in ("sparsh", "sparsh_nofreeze")
    is_dinov2 = args.model in ("dinov2", "dinov2_nofreeze")
    official = is_sparsh and (args.encoder is None or args.encoder.suffix == ".safetensors")
    if official and size % 16:
        parser.error("Sparsh-DINO requires --size divisible by 16")
    if is_dinov2 and size % 14:
        parser.error("DINOv2 requires --size divisible by 14")
    extra_roots = []
    if args.augment_train is not None:
        aug = args.augment_train
        if (aug / "train").is_dir():
            aug = aug / "train"
        if not aug.is_dir():
            parser.error("--augment-train folder does not exist")
        extra_roots.append(aug)
    normalize = not args.no_normalize
    print(f"ImageNet normalization: {'off' if args.no_normalize else 'on'}")
    if args.mask_prob > 0:
        print(f"Random block mask: prob {args.mask_prob} | area {low:.2f}-{high:.2f} (train only)")
    train_dataset = MaterialDataset(args.data / "train", size, args.backgrounds,
                                    extra_roots=extra_roots, normalize=normalize,
                                    mask_prob=args.mask_prob, mask_range=(low, high))
    if extra_roots:
        print(f"train images: {len(train_dataset)} "
              f"({train_dataset.n_base} base + {train_dataset.n_extra} augmented)")
    train = DataLoader(train_dataset,
                      args.batch_size, shuffle=True, num_workers=args.num_workers,
                      worker_init_fn=seed_worker, generator=loader_generator)
    val = DataLoader(MaterialDataset(args.data / "val", size, args.backgrounds,
                                             normalize=normalize),
                     args.batch_size, num_workers=args.num_workers,
                     worker_init_fn=seed_worker)
    if args.model == "cnn":
        model = MaterialCNN()
    elif is_sparsh:
        freeze = args.model == "sparsh"
        if official:
            print("Loading Sparsh-DINO Base from", args.encoder or "Hugging Face")
            model = SparshClassifier.from_pretrained(args.encoder, freeze=freeze)
        else:
            model = SparshClassifier.from_torchscript(args.encoder, freeze=freeze)
    else:
        freeze = args.model == "dinov2"
        if args.encoder is not None and args.encoder.suffix in (".pt", ".torchscript", ".ts"):
            model = DinoV2Classifier.from_torchscript(args.encoder, freeze=freeze)
        else:
            print("Loading DINOv2 Base from", args.encoder or "Hugging Face")
            model = DinoV2Classifier.from_pretrained(args.encoder, freeze=freeze)
    print(f"Training {args.model} on {device}")
    model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)
    base = model.module if isinstance(model, torch.nn.DataParallel) else model
    trainable = base if args.model in ("cnn", "sparsh_nofreeze", "dinov2_nofreeze") else base.head
    optimizer = torch.optim.Adam(trainable.parameters(), lr=args.lr)
    output = args.output or Path("checkpoints") / f"{args.model}_best.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        title = f"Epoch {epoch}/{args.epochs}"
        train_loss, train_acc = run_epoch(model, train, device, title + " train", optimizer)
        val_loss, val_acc = run_epoch(model, val, device, title + " val")
        print(f"{title} | train loss {train_loss:.4f} | train acc {train_acc:.2%} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.2%}", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({
                "model": args.model, "classes": MATERIALS, "size": size,
                "epoch": epoch, "val_acc": best, "seed": args.seed,
                "deterministic": deterministic, "normalize": normalize,
                "state_dict": trainable.state_dict(),
            }, output)
    print(f"Best validation accuracy {best:.2%} | saved {output}")


if __name__ == "__main__":
    main()
