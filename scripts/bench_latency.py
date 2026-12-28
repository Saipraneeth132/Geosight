"""CPU latency benchmark for the committed weights/damage_unet.onnx model.

Runs warmup + timed inference on 256x256 pre/post input (CPUExecutionProvider)
and reports p50 / p95 / mean latency plus model size. Output is saved to
eval/latency_cpu.json and cited in README.md.

Usage:
    python scripts/bench_latency.py
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = Path("weights/damage_unet.onnx")
OUT_PATH = Path("eval/latency_cpu.json")
IMAGE_SIZE = 256
WARMUP = 10
RUNS = 100


import rasterio


def _load_rgb_uint8(path: Path) -> np.ndarray:
    """Read first 3 bands of a GeoTIFF as HxWx3 uint8 (percentile stretch)."""
    with rasterio.open(path) as src:
        data = src.read()  # (bands, H, W)
    rgb = np.stack([data[0], data[1], data[2]], axis=-1).astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for i in range(3):
        band = rgb[:, :, i]
        lo = np.percentile(band, 2)
        hi = np.percentile(band, 98)
        if hi <= lo:
            hi = lo + 1.0
        out[:, :, i] = np.clip((band - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return out


def _preprocess(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((size, size), Image.BILINEAR)
    arr = np.array(img).astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_name = session.get_outputs()[0].name

    # Use bundled Sentinel-2 sample as realistic input.
    pre = _preprocess(_load_rgb_uint8(Path("samples/sentinel_pre.tif")))
    post = _preprocess(_load_rgb_uint8(Path("samples/sentinel_post.tif")))

    if len(input_names) >= 2:
        inputs = {input_names[0]: pre, input_names[1]: post}
    else:
        inputs = {input_names[0]: pre}

    # Warmup.
    for _ in range(WARMUP):
        session.run([output_name], inputs)

    # Timed runs.
    latencies = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        session.run([output_name], inputs)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies.sort()
    n = len(latencies)
    p50 = latencies[n // 2]
    p95 = latencies[int(n * 0.95) - 1]
    mean = statistics.mean(latencies)

    model_size_mb = MODEL_PATH.stat().st_size / (1024.0 * 1024.0)

    result = {
        "model": str(MODEL_PATH),
        "model_size_mb": round(model_size_mb, 3),
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "provider": "CPUExecutionProvider",
        "warmup": WARMUP,
        "runs": RUNS,
        "latency_ms": {
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "mean": round(mean, 3),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Model size: {model_size_mb:.3f} MB")
    print(f"CPU latency (n={RUNS}): p50={p50:.3f} ms  p95={p95:.3f} ms  mean={mean:.3f} ms")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
