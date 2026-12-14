"""Train a material classifier on the existing DIGIT train/val split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import MATERIALS, MaterialCNN, SparshClassifier


class MaterialDataset(Dataset):
    def __init__(self, root, size, backgrounds=None):
        self.backgrounds = {}
        if backgrounds:
            for sensor in ("DIGIT1", "DIGIT2"):
                with Image.open(backgrounds / f"{sensor}_train.png") as bg:
                    self.backgrounds[sensor] = np.array(bg.convert("RGB"), dtype=np.int16)
        self.size = size
        self.samples = []
        for label, material in enumerate(MATERIALS):
            paths = sorted(root.glob(f"*/{material}/*.png"))
            if not paths:
                raise FileNotFoundError(f"No PNGs for {material} under {root}")
            self.samples.extend((path, label) for path in paths)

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
        return pixels.permute(2, 0, 1).float() / 255, label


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
    parser.add_argument("--model", choices=["cnn", "sparsh"], default="cnn")
    parser.add_argument("--encoder", type=Path, help="Optional local .safetensors or TorchScript encoder")
    parser.add_argument("--backgrounds", type=Path, help="Folder of DIGIT1_train.png and DIGIT2_train.png")
    parser.add_argument("--data", type=Path, default=Path("material_dataset_split"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--size", type=int, help="Square image width (CNN 96, Sparsh 224)")
    parser.add_argument("--output", type=Path, help="Best checkpoint path")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.encoder and not args.encoder.is_file():
        parser.error("--encoder file does not exist")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = args.size if args.size is not None else (96 if args.model == "cnn" else 224)
    if size < 8:
        parser.error("--size must be at least 8")
    official = args.model == "sparsh" and (args.encoder is None or args.encoder.suffix == ".safetensors")
    if official and size % 16:
        parser.error("Sparsh-DINO requires --size divisible by 16")
    train = DataLoader(MaterialDataset(args.data / "train", size, args.backgrounds), args.batch_size, shuffle=True)
    val = DataLoader(MaterialDataset(args.data / "val", size, args.backgrounds), args.batch_size)
    if args.model == "cnn":
        model = MaterialCNN()
    elif official:
        print("Loading Sparsh-DINO Base from", args.encoder or "Hugging Face")
        model = SparshClassifier.from_pretrained(args.encoder)
    else:
        model = SparshClassifier.from_torchscript(args.encoder)
    print(f"Training {args.model} on {device}")
    model.to(device)
    trainable = model if args.model == "cnn" else model.head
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
                "epoch": epoch, "val_acc": best, "state_dict": trainable.state_dict(),
            }, output)
    print(f"Best validation accuracy {best:.2%} | saved {output}")


if __name__ == "__main__":
    main()
