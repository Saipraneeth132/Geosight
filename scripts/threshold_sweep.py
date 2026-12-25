"""Threshold sweep on the bundled Sentinel-2 pair.

Prints a markdown table of flooded / vegetation-loss area at NDWI / NDVI
thresholds 0.05 / 0.10 / 0.15. All numbers are computed from real pixel data
in samples/sentinel_pre.tif and samples/sentinel_post.tif — nothing fabricated.

Usage:
    python scripts/threshold_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from backend.spectral import threshold_sweep
except ModuleNotFoundError:  # Allows `python scripts/threshold_sweep.py` from repo root.
    from spectral import threshold_sweep  # type: ignore


def main() -> None:
    pre = Path("samples/sentinel_pre.tif")
    post = Path("samples/sentinel_post.tif")
    if not pre.exists() or not post.exists():
        raise FileNotFoundError(f"Missing sample pair: {pre} / {post}")

    results = threshold_sweep(pre, post)

    print("# Threshold Sweep — Bundled Sentinel-2 Pair (real numbers only)\n")
    print("| Flood NDWI threshold | Vegetation loss NDVI threshold | Flooded px | Flooded area (km²) | Veg-loss px | Veg-loss area (km²) |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['flood_ndwi_threshold']} | {r['vegetation_loss_threshold']} | "
            f"{r['flooded_pixel_count']:,} | {r['flooded_area_sq_km']:.4f} | "
            f"{r['vegetation_loss_pixel_count']:,} | {r['vegetation_loss_area_sq_km']:.4f} |"
        )


if __name__ == "__main__":
    main()
