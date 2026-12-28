"""Generate a tiny synthetic xView2-style dataset for smoke-training smoke checks.

Creates dummy pre/post RGB PNG pairs and uint8 damage-mask PNGs under
data/xview2/{train,val,test}/{images,labels} using the exact naming convention
expected by ml/train.py (pre_<stem>.png, post_<stem>.png,
damage_mask_<stem>.png).

This is NOT real xView2 data. It exists only so a fresh clone can run:
    python scripts/generate_synthetic_xview2.py
    python ml/train.py --smoke
end-to-end without downloading external assets.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = {0: "background", 1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
N_CLASSES = 5
SIZE = 256

# Class frequency weights (heavily background-dominated, like real damage data).
CLASS_PROBS = np.array([0.85, 0.10, 0.03, 0.015, 0.005], dtype=np.float64)
CLASS_PROBS = CLASS_PROBS / CLASS_PROBS.sum()


def _random_rgb(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 256, size=(SIZE, SIZE, 3), dtype=np.uint8)


def _random_mask(rng: np.random.Generator) -> np.ndarray:
    flat = rng.choice(N_CLASSES, size=SIZE * SIZE, p=CLASS_PROBS)
    return flat.reshape(SIZE, SIZE).astype(np.uint8)


def _write_pair(split: str, index: int, rng: np.random.Generator, root: Path) -> None:
    stem = f"event_{split}_{index:03d}"
    pre_img = Image.fromarray(_random_rgb(rng), mode="RGB")
    post_img = Image.fromarray(_random_rgb(rng), mode="RGB")
    mask_img = Image.fromarray(_random_mask(rng), mode="L")

    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    pre_img.save(img_dir / f"pre_{stem}.png")
    post_img.save(img_dir / f"post_{stem}.png")
    mask_img.save(lbl_dir / f"damage_mask_{stem}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a tiny synthetic xView2-style dataset.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/xview2"))
    ap.add_argument("--train", type=int, default=8)
    ap.add_argument("--val", type=int, default=4)
    ap.add_argument("--test", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)

    for split, n in (("train", args.train), ("val", args.val), ("test", args.test)):
        for i in range(n):
            _write_pair(split, i, rng, root)

    total = args.train + args.val + args.test
    print(f"Synthetic xView2 dataset written to {root}")
    print(f"  train={args.train} val={args.val} test={args.test} (total {total} pairs)")
    print("Run: python ml/train.py --data-dir data/xview2 --epochs 2 --batch 2 --smoke")


if __name__ == "__main__":
    main()
