"""Train the SiameseDamageUNet on paired pre/post satellite imagery.

Expected data layout (xView2-style, split by event to avoid leakage):

    <data-dir>/
      train/
        images/   # pre_*.png / post_*.png pairs
        labels/   # damage_mask_*.png (uint8: 0=background, 1..4=damage class)
      val/
        images/
        labels/
      test/
        images/
        labels/

Each pre/post image pair shares a base stem:
    pre_event_001.png  +  post_event_001.png  +  damage_mask_event_001.png

Class mapping (matches backend/inference.py CLASS_NAMES):
    0 = background, 1 = no-damage, 2 = minor-damage,
    3 = major-damage, 4 = destroyed

Usage (local smoke test, CPU, writes only to runs/smoke/):
    python ml/train.py --data-dir data/xview2 --epochs 2 --batch 2 --smoke

Usage (full training, e.g. Kaggle/Colab T4):
    python ml/train.py --data-dir data/xview2 --epochs 20 --batch 4 --lr 1e-4 --out runs/train
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    from ml.damage_model import SiameseDamageUNet, build_model
except ModuleNotFoundError:  # Allows `python ml/train.py` from repo root.
    from damage_model import SiameseDamageUNet, build_model  # type: ignore

try:
    from ml.export_onnx import export_to_onnx
except ModuleNotFoundError:  # type: ignore[no-redef]
    from export_onnx import export_to_onnx  # type: ignore

CLASS_NAMES = {0: "background", 1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
N_CLASSES = 5


class PairedDamageDataset(Dataset):
    """Pairs pre/post PNGs with a uint8 damage mask PNG."""

    def __init__(self, image_dir: str | Path, label_dir: str | Path, size: int = 256) -> None:
        from PIL import Image as PILImage

        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.size = size

        pre_files = sorted(self.image_dir.glob("pre_*.png"))
        self.samples = []
        for pre in pre_files:
            stem = pre.name[len("pre_"):]
            post = self.image_dir / ("post_" + stem)
            label = self.label_dir / ("damage_mask_" + stem)
            if post.exists() and label.exists():
                self.samples.append((pre, post, label))

        if not self.samples:
            raise FileNotFoundError(
                f"No valid pre/post/label triples found in {image_dir} / {label_dir}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image as PILImage

        pre_path, post_path, label_path = self.samples[idx]
        pre = np.array(PILImage.open(pre_path).convert("RGB").resize((self.size, self.size), PILImage.BILINEAR)).astype(np.float32) / 255.0
        post = np.array(PILImage.open(post_path).convert("RGB").resize((self.size, self.size), PILImage.BILINEAR)).astype(np.float32) / 255.0
        mask = np.array(PILImage.open(label_path).resize((self.size, self.size), PILImage.NEAREST)).astype(np.int64)

        pre = np.transpose(pre, (2, 0, 1))
        post = np.transpose(post, (2, 0, 1))

        return {
            "pre": torch.from_numpy(pre),
            "post": torch.from_numpy(post),
            "mask": torch.from_numpy(mask),
            "stem": pre_path.stem,
        }


def _compute_class_weights(masks: list[np.ndarray], n_classes: int = N_CLASSES) -> torch.Tensor:
    """Inverse-frequency class weights over all training masks (dynamic, not hardcoded)."""
    counts = np.zeros(n_classes, dtype=np.float64)
    total = 0
    for m in masks:
        for c in range(n_classes):
            counts[c] += int(np.sum(m == c))
        total += m.size
    # Avoid division by zero for absent classes.
    freq = counts / max(total, 1)
    weights = 1.0 / np.maximum(freq, 1e-6)
    weights = weights / weights.sum() * n_classes  # normalize so mean weight = 1
    return torch.from_numpy(weights.astype(np.float32))


def _hist_and_iou(confusion: np.ndarray) -> dict:
    """Per-class IoU and F1 from a confusion matrix (rows=gt, cols=pred)."""
    n = confusion.shape[0]
    iou_per_class = {}
    f1_per_class = {}
    for c in range(n):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom_iou = tp + fp + fn
        denom_f1 = 2 * tp + fp + fn
        iou_per_class[c] = tp / denom_iou if denom_iou > 0 else 0.0
        f1_per_class[c] = (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0
    mean_iou = float(np.mean(list(iou_per_class.values())))
    macro_f1 = float(np.mean(list(f1_per_class.values())))
    return {"iou": iou_per_class, "f1": f1_per_class, "mean_iou": mean_iou, "macro_f1": macro_f1}


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module, n_classes: int = N_CLASSES):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)

    with torch.no_grad():
        for batch in loader:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            mask = batch["mask"].to(device)
            logits = model(pre, post)
            loss = criterion(logits, mask)
            total_loss += float(loss.item())
            n_batches += 1
            pred = logits.argmax(1).cpu().numpy()
            gt = mask.cpu().numpy()
            for p, g in zip(pred, gt):
                for c in range(n_classes):
                    confusion[c, c] += int(np.sum((p == c) & (g == c)))
                    # off-diagonal not needed for IoU/F1 beyond row/col sums above
            # More precise confusion: rows=gt, cols=pred
            confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
            for p, g in zip(pred, gt):
                for c in range(n_classes):
                    confusion[c, c] += int(np.sum((p == c) & (g == c)))
                for r in range(n_classes):
                    for c in range(n_classes):
                        if r == c:
                            continue
                        confusion[r, c] += int(np.sum((g == r) & (p == c)))

    metrics = _hist_and_iou(confusion)
    metrics["loss"] = total_loss / max(n_batches, 1)
    return metrics


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in tqdm(loader, desc="train", leave=False):
        pre = batch["pre"].to(device)
        post = batch["post"].to(device)
        mask = batch["mask"].to(device)
        optimizer.zero_grad()
        logits = model(pre, post)
        loss = criterion(logits, mask)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SiameseDamageUNet on paired damage data.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Root with train/val/test image/label dirs.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", type=Path, default=Path("runs/train"))
    ap.add_argument("--smoke", action="store_true", help="Smoke test: 2 epochs, tiny subset, writes only to runs/smoke/.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path("runs/smoke") if args.smoke else args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    train_img = args.data_dir / "train" / "images"
    train_lbl = args.data_dir / "train" / "labels"
    val_img = args.data_dir / "val" / "images"
    val_lbl = args.data_dir / "val" / "labels"

    train_ds = PairedDamageDataset(train_img, train_lbl, size=args.size)
    val_ds = PairedDamageDataset(val_img, val_lbl, size=args.size)

    if args.smoke:
        # Tiny deterministic subset for a fast local smoke run.
        train_indices = list(range(min(8, len(train_ds))))
        val_indices = list(range(min(4, len(val_ds))))
        train_ds = torch.utils.data.Subset(train_ds, train_indices)
        val_ds = torch.utils.data.Subset(val_ds, val_indices)
        print(f"SMOKE MODE: train={len(train_ds)} val={len(val_ds)} epochs={args.epochs}")
        epochs = max(1, min(args.epochs, 2))
    else:
        epochs = args.epochs
        print(f"train={len(train_ds)} val={len(val_ds)} epochs={epochs}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    # Dynamic inverse-frequency class weights from training masks.
    train_masks = []
    for i in range(len(train_ds)):
        sample = train_ds[i] if not isinstance(train_ds, torch.utils.data.Subset) else train_ds.dataset.samples[train_ds.indices[i]]
        # Load mask via dataset __getitem__ is expensive; instead read label file directly.
        from PIL import Image as PILImage
        label_path = Path(sample[2]) if isinstance(sample, tuple) else None
        if label_path is None:
            # Subset case: indices point into parent dataset.
            label_path = Path(train_ds.dataset.samples[train_ds.indices[i]][2] if hasattr(train_ds, 'dataset') else train_ds.samples[i][2])
        train_masks.append(np.array(PILImage.open(label_path)))

    class_weights = _compute_class_weights(train_masks, N_CLASSES).to(device)
    print(f"Class weights: {[round(float(w), 3) for w in class_weights]}")

    model = SiameseDamageUNet(in_channels=3, num_classes=N_CLASSES, base=32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_miou = -1.0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = _evaluate(model, val_loader, device, criterion, N_CLASSES)
        dt = time.perf_counter() - t0

        epoch_record = {
            "epoch": ep,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_mean_iou": round(val_metrics["mean_iou"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_iou_per_class": {str(c): round(v, 4) for c, v in val_metrics["iou"].items()},
            "val_f1_per_class": {str(c): round(v, 4) for c, v in val_metrics["f1"].items()},
            "sec": round(dt, 1),
        }
        history.append(epoch_record)
        print(
            f"epoch {ep:2d}/{epochs}  train_loss {train_loss:.4f}  "
            f"val_loss {val_metrics['loss']:.4f}  val_mIoU {val_metrics['mean_iou']:.4f}  "
            f"val_macroF1 {val_metrics['macro_f1']:.4f}  ({dt:.1f}s)"
        )

        if val_metrics["mean_iou"] > best_miou:
            best_miou = val_metrics["mean_iou"]
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "best_miou": best_miou}, out_dir / "best.pt")
            print(f"  -> new best val_mIoU {best_miou:.4f}, saved best.pt")

    torch.save({"state_dict": model.state_dict(), "epoch": epochs, "best_miou": best_miou}, out_dir / "last.pt")
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_miou": round(best_miou, 4),
                "epochs": epochs,
                "class_weights": [round(float(w), 4) for w in class_weights],
                "history": history,
                "is_smoke": bool(args.smoke),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved metrics: {metrics_path}")

    if not args.smoke:
        # Export trained ONNX from the best checkpoint.
        ckpt = out_dir / "best.pt"
        onnx_out = Path("weights") / "damage_unet.onnx"
        print(f"Exporting trained ONNX from {ckpt} -> {onnx_out}")
        export_to_onnx(output_path=onnx_out, checkpoint_path=ckpt, height=args.size, width=args.size)
        print("ONNX export complete.")
    else:
        # Smoke: export a smoke ONNX strictly inside runs/smoke/, never touching weights/.
        smoke_onnx = out_dir / "damage_unet_smoke.onnx"
        export_to_onnx(output_path=smoke_onnx, height=args.size, width=args.size)
        print(f"Smoke ONNX (untrained, demo only): {smoke_onnx}")


if __name__ == "__main__":
    main()
