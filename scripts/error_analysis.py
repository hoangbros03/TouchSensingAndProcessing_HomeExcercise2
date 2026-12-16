"""Error analysis for a trained material classifier checkpoint.

Loads a ``.pt`` checkpoint saved by ``scripts/train.py`` (frozen Sparsh/DINOv2
head-only checkpoints as well as full CNN / no-freeze checkpoints), runs it
over a data split, and writes:

- ``report.txt`` / ``metrics.json``: accuracy, per-class precision/recall/F1,
  confusion matrix, most-confused pairs, per-sensor accuracy.
- ``confusion_matrix.csv``: raw confusion matrix (rows = true, cols = pred).
- ``errors.csv``: every misclassified sample, ranked by predicted confidence.
- ``wrong/``: the top-N most confident errors as viewable PNGs.
- ``contact_sheet.png``: grid of the top-N errors (true -> pred + confidence).
- ``confusion_matrix.png``: heatmap, only if matplotlib is installed.

Example (frozen Sparsh, same preprocessing as training)::

    uv run --extra models python scripts/error_analysis.py checkpoints/sparsh_best.pt \\
        --encoder /path/to/dino_vitbase.safetensors \\
        --data material_dataset_split --split test \\
        --backgrounds background_results --output-dir error_analysis_sparsh
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MATERIALS, DinoV2Classifier, MaterialCNN, SparshClassifier
from train import MaterialDataset

FROZEN = {"sparsh", "dinov2"}
NOFREEZE = {"sparsh_nofreeze", "dinov2_nofreeze"}


def build_model(kind, encoder, freeze):
    if kind == "cnn":
        return MaterialCNN()
    if kind in ("sparsh", "sparsh_nofreeze"):
        if encoder is not None and encoder.suffix in (".pt", ".torchscript", ".ts"):
            return SparshClassifier.from_torchscript(encoder, freeze=freeze)
        print("Loading Sparsh-DINO Base from", encoder or "Hugging Face")
        return SparshClassifier.from_pretrained(encoder, freeze=freeze)
    if encoder is not None and encoder.suffix in (".pt", ".torchscript", ".ts"):
        return DinoV2Classifier.from_torchscript(encoder, freeze=freeze)
    print("Loading DINOv2 Base from", encoder or "Hugging Face")
    return DinoV2Classifier.from_pretrained(encoder, freeze=freeze)


def load_checkpoint_weights(model, kind, state):
    """Checkpoints from train.py hold only the head for frozen models."""
    base = model.module if isinstance(model, torch.nn.DataParallel) else model
    if kind in FROZEN:
        base.head.load_state_dict(state)
        return "head-only"
    try:
        base.load_state_dict(state)
        return "full"
    except RuntimeError:
        base.head.load_state_dict(state)
        return "head-only (fallback)"


def confusion_stats(cm):
    """Per-class precision/recall/F1 from a confusion matrix (rows=true)."""
    out = {}
    for i, name in enumerate(MATERIALS):
        tp = int(cm[i, i])
        pred_p = int(cm[:, i].sum())
        true_p = int(cm[i, :].sum())
        prec = tp / pred_p if pred_p else 0.0
        rec = tp / true_p if true_p else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[name] = {"precision": prec, "recall": rec, "f1": f1,
                     "support": true_p, "correct": tp}
    return out


def ascii_confusion(cm, width=9):
    head = "true\\pred".ljust(width) + "".join(m[:width - 1].ljust(width) for m in MATERIALS)
    rows = [head]
    for i, name in enumerate(MATERIALS):
        rows.append(name.ljust(width) + "".join(str(int(v)).ljust(width) for v in cm[i]))
    return "\n".join(rows)


def draw_contact_sheet(entries, out_path, thumb=224, cols=5):
    """Grid of error thumbnails with a caption bar under each."""
    bar = 30
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + bar)), "white")
    pen = ImageDraw.Draw(sheet)
    for k, e in enumerate(entries):
        with Image.open(e["path"]) as img:
            tile = img.convert("RGB").resize((thumb, thumb))
        x, y = (k % cols) * thumb, (k // cols) * (thumb + bar)
        sheet.paste(tile, (x, y))
        pen.rectangle([x, y + thumb, x + thumb, y + thumb + bar], fill="black")
        pen.text((x + 4, y + thumb + 8),
                 f"{e['true']}->{e['pred']} p={e['prob_pred']:.2f}", fill="white")
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help=".pt file saved by train.py")
    parser.add_argument("--encoder", type=Path, default=None,
                        help="Sparsh/DINOv2 encoder (.safetensors dir/file or "
                             "TorchScript .pt/.ts); omit for Hugging Face cache")
    parser.add_argument("--data", type=Path, default=Path("material_dataset_split"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--backgrounds", type=Path, default=None,
                        help="Folder of DIGIT1_train.png / DIGIT2_train.png "
                             "(use exactly as in training)")
    parser.add_argument("--size", type=int, default=None,
                        help="Square image width (default: value stored in checkpoint)")
    parser.add_argument("--normalize", dest="normalize", action="store_true", default=None,
                        help="Apply ImageNet mean/std (default: checkpoint value)")
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu | cuda | cuda:0 ...")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-save", type=int, default=50,
                        help="How many top-confidence errors to save as PNGs")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    kind = ckpt.get("model", "cnn")
    if kind not in FROZEN | NOFREEZE | {"cnn"}:
        parser.error(f"unknown model in checkpoint: {kind!r}")
    size = args.size if args.size is not None else ckpt.get("size", 96 if kind == "cnn" else 224)
    normalize = args.normalize if args.normalize is not None else ckpt.get("normalize", True)
    if kind in ("sparsh", "sparsh_nofreeze") and size % 16:
        parser.error("Sparsh-DINO requires --size divisible by 16")
    if kind in ("dinov2", "dinov2_nofreeze") and size % 14:
        parser.error("DINOv2 requires --size divisible by 14")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(kind, args.encoder, freeze=(kind in FROZEN))
    loaded = load_checkpoint_weights(model, kind, ckpt["state_dict"])
    model.to(device).eval()
    print(f"Checkpoint {args.checkpoint} | model={kind} | epoch={ckpt.get('epoch')} | "
          f"ckpt val_acc={ckpt.get('val_acc', float('nan')):.2%} | weights={loaded}")
    print(f"Eval {args.split} | size={size} | normalize={'on' if normalize else 'off'} | device={device}")

    dataset = MaterialDataset(args.data / args.split, size, args.backgrounds, normalize=normalize)
    loader = DataLoader(dataset, args.batch_size, num_workers=args.num_workers)
    paths = [p for p, _ in dataset.samples]

    all_pred, all_true, all_conf, all_true_conf = [], [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            prob = torch.softmax(logits, dim=1)
            pred = logits.argmax(1).cpu()
            all_pred.append(pred)
            all_true.append(labels)
            all_conf.append(prob[torch.arange(len(pred)), pred].cpu())
            all_true_conf.append(prob[torch.arange(len(labels)), labels].cpu())
    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
    conf = torch.cat(all_conf).numpy()
    true_conf = torch.cat(all_true_conf).numpy()

    n = len(true)
    acc = float((pred == true).mean())
    n_classes = len(MATERIALS)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    stats = confusion_stats(cm)

    pairs = [((MATERIALS[t], MATERIALS[p]), int(cm[t, p]))
             for t in range(n_classes) for p in range(n_classes) if t != p and cm[t, p] > 0]
    pairs.sort(key=lambda kv: kv[1], reverse=True)

    sensors = [p.parent.parent.name if len(p.parts) >= 3 else "unknown" for p in paths]
    sensor_acc = {}
    for s in sorted(set(sensors)):
        idx = [i for i, x in enumerate(sensors) if x == s]
        sensor_acc[s] = {"n": len(idx), "acc": float((pred[idx] == true[idx]).mean())}

    errors = [
        {"path": str(paths[i]), "sensor": sensors[i],
         "true": MATERIALS[true[i]], "pred": MATERIALS[pred[i]],
         "prob_pred": float(conf[i]), "prob_true": float(true_conf[i])}
        for i in range(n) if pred[i] != true[i]
    ]
    errors.sort(key=lambda e: e["prob_pred"], reverse=True)

    out = args.output_dir or Path(f"error_analysis_{kind}_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    wrong_dir = out / "wrong"
    wrong_dir.mkdir(exist_ok=True)
    for rank, e in enumerate(errors[:args.max_save], 1):
        with Image.open(e["path"]) as img:
            img.convert("RGB").save(
                wrong_dir / f"{rank:03d}_p{e['prob_pred']:.2f}"
                             f"_{e['true']}_as_{e['pred']}_{e['sensor']}.png")
    if errors:
        draw_contact_sheet(errors[:args.max_save], out / "contact_sheet.png")
    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true/pred", *MATERIALS])
        for i, name in enumerate(MATERIALS):
            w.writerow([name, *cm[i].tolist()])
    with open(out / "errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "path", "sensor", "true", "pred",
                                          "prob_pred", "prob_true"])
        w.writeheader()
        for rank, e in enumerate(errors, 1):
            w.writerow({"rank": rank, **e})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_classes), MATERIALS)
        ax.set_yticks(range(n_classes), MATERIALS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix.png", dpi=150)
        plt.close(fig)
        heatmap = "confusion_matrix.png"
    except ImportError:
        heatmap = "skipped (matplotlib not installed)"

    lines = [
        f"Error analysis | {datetime.now():%Y-%m-%d %H:%M} | {args.checkpoint} on {args.split}",
        f"Samples: {n} | accuracy: {acc:.2%} | errors: {len(errors)}",
        "",
        "Per-class precision / recall / F1:",
    ]
    for name in MATERIALS:
        s = stats[name]
        lines.append(f"  {name:<8} P={s['precision']:.3f} R={s['recall']:.3f} "
                     f"F1={s['f1']:.3f} (support {s['support']})")
    lines += ["",
              "Confusion matrix (rows=true, cols=pred):",
              ascii_confusion(cm),
              "",
              "Most-confused pairs (true -> pred):"]
    lines += [f"  {a} -> {b}: {c}" for (a, b), c in pairs[:10]] or ["  (none)"]
    lines += ["", "Accuracy by sensor:"]
    lines += [f"  {s}: {v['acc']:.2%} ({v['n']})" for s, v in sensor_acc.items()]
    lines += ["",
              f"Mean confidence: correct {conf[pred == true].mean():.3f} | "
              f"errors {conf[pred != true].mean():.3f}" if errors else "",
              f"Saved top {min(args.max_save, len(errors))} errors -> {wrong_dir}",
              f"Files: report.txt, metrics.json, confusion_matrix.csv ({heatmap}), "
              "errors.csv, contact_sheet.png"]
    report = "\n".join(L for L in lines if L != "")
    print("\n" + report + "\n")
    (out / "report.txt").write_text(report + "\n")
    (out / "metrics.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "split": args.split, "n": n,
        "accuracy": acc, "n_errors": len(errors), "per_class": stats,
        "confusion_matrix": cm.tolist(), "classes": list(MATERIALS),
        "confused_pairs": [{"true": a, "pred": b, "count": c} for (a, b), c in pairs],
        "sensor_accuracy": sensor_acc,
    }, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
