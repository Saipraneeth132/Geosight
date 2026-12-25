"""Evaluate the trained SiameseDamageUNet ONNX model on a held-out test set.

Writes eval/test_metrics.json with per-class IoU/F1, macro F1, mean IoU,
overall accuracy, confusion matrix, and per-class pixel counts.

This script is the source of truth for the model_status gate in backend/main.py:
model_status flips to "trained" only when eval/test_metrics.json exists with
is_smoke == False.

Usage:
    python ml/eval.py --data-dir data/xview2 --model weights/damage_unet.onnx --size 256 --out eval
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image as PILImage
from tqdm.auto import tqdm

try:
    from ml.train import PairedDamageDataset, N_CLASSES, CLASS_NAMES
except ModuleNotFoundError:  # Allows `python ml/eval.py` from repo root.
    from train import PairedDamageDataset, N_CLASSES, CLASS_NAMES  # type: ignore


def _hist_and_iou(confusion: np.ndarray) -> dict:
    n = confusion.shape[0]
    iou_per_class = {}
    f1_per_class = {}
    for c in range(n):
        tp = int(confusion[c, c])
        fp = int(confusion[:, c].sum()) - tp
        fn = int(confusion[c, :].sum()) - tp
        denom_iou = tp + fp + fn
        denom_f1 = 2 * tp + fp + fn
        iou_per_class[c] = tp / denom_iou if denom_iou > 0 else 0.0
        f1_per_class[c] = (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0
    mean_iou = float(np.mean(list(iou_per_class.values())))
    macro_f1 = float(np.mean(list(f1_per_class.values())))
    overall_acc = float(np.trace(confusion)) / float(confusion.sum()) if confusion.sum() > 0 else 0.0
    return {
        "iou": {str(c): round(v, 4) for c, v in iou_per_class.items()},
        "f1": {str(c): round(v, 4) for c, v in f1_per_class.items()},
        "mean_iou": round(mean_iou, 4),
        "macro_f1": round(macro_f1, 4),
        "overall_accuracy": round(overall_acc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate damage_unet.onnx on held-out test set.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Root with test/images and test/labels.")
    ap.add_argument("--model", type=Path, default=Path("weights/damage_unet.onnx"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", type=Path, default=Path("eval"))
    args = ap.parse_args()

    test_img = args.data_dir / "test" / "images"
    test_lbl = args.data_dir / "test" / "labels"
    ds = PairedDamageDataset(test_img, test_lbl, size=args.size)

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_name = session.get_outputs()[0].name

    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    total_time = 0.0
    n = 0

    for i in tqdm(range(len(ds)), desc="eval", leave=False):
        sample = ds[i]
        pre = sample["pre"].numpy().astype(np.float32)
        post = sample["post"].numpy().astype(np.float32)
        gt = sample["mask"].numpy().astype(np.int64)

        if len(input_names) >= 2:
            ort_inputs = {input_names[0]: pre[None], input_names[1]: post[None]}
        else:
            ort_inputs = {input_names[0]: pre[None]}

        t0 = time.perf_counter()
        logits = session.run([output_name], ort_inputs)[0]
        total_time += time.perf_counter() - t0
        n += 1

        pred = logits[0].argmax(0).astype(np.int64)
        for r in range(N_CLASSES):
            for c in range(N_CLASSES):
                confusion[r, c] += int(np.sum((gt == r) & (pred == c)))

    metrics = _hist_and_iou(confusion)
    metrics["n_samples"] = n
    metrics["mean_inference_latency_ms"] = round((total_time / max(n, 1)) * 1000.0, 3)
    metrics["model"] = str(args.model)
    metrics["is_smoke"] = False
    metrics["confusion_matrix"] = confusion.tolist()
    metrics["per_class_pixel_counts"] = {
        CLASS_NAMES[c]: int(confusion[:, c].sum()) for c in range(N_CLASSES)
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved eval metrics: {metrics_path}")
    print(f"  mean IoU: {metrics['mean_iou']}  macro F1: {metrics['macro_f1']}  "
          f"overall acc: {metrics['overall_accuracy']}  samples: {n}")


if __name__ == "__main__":
    main()
