# GeoSight

GeoSight is a Sentinel-2 spectral analysis and geospatial visualization dashboard for flood and change detection. It combines a FastAPI backend, Rasterio-based spectral processing, ONNX Runtime inference, and a React + Leaflet frontend (Esri World Imagery basemap).

![GeoSight dashboard](docs/dashboard.png)

## What It Does

- **Radiometric spectral engine (real calculations):** Loads 4-band Sentinel-2 L2A GeoTIFFs (`red`, `green`, `blue`, `nir`), applies L2A reflectance scaling (`DN * 0.0001`), computes true radiometric `NDVI = (NIR - Red) / (NIR + Red + 1e-8)` and `NDWI = (Green - NIR) / (Green + NIR + 1e-8)`, derives pre/post deltas (`ΔNDVI`, `ΔNDWI`), and calculates flooded / vegetation-loss areas from raster pixel resolution.
- **FastAPI endpoints:** Serves analysis APIs (`/api/health`, `/api/samples`, `/api/analyze/spectral`, `/api/analyze/damage`) with WGS84 bounds for map overlay alignment.
- **React + Leaflet dashboard:** Dark geospatial UI with dataset selection/upload, Esri World Imagery basemap, layer toggles, opacity control, damage polygon popups, and telemetry KPIs.
- **ONNX Siamese U-Net integration demo:** Loads a PyTorch-exported Siamese U-Net via ONNX Runtime to run an end-to-end pre/post inference pipeline (5-class mask, GeoJSON polygons, per-class pixel counts, latency). Uses trained `weights/damage_unet.onnx` (see honest positioning below); falls back to an untrained architecture demo if weights/eval artifacts are missing.

## Honest Positioning (read before citing results)

**Verified / real:** The Sentinel-2 spectral metrics (NDVI, NDWI, deltas, flooded and vegetation-loss areas) are genuine radiometric calculations computed from actual band values and geotransform pixel area, with pixel-level alignment checks.

**v1 trained damage model:** `weights/damage_unet.onnx` is a trained Siamese U-Net exported from xView2 Tier 1 (held-out unseen-event test split: `n_samples` = 670). Validation mIoU = 0.2211; held-out test mIoU = 0.2084, macro F1 = 0.2642, overall accuracy = 0.7703 (`is_smoke: false`). This is a v1 baseline with moderate mIoU, not production-grade damage detection — interpret results accordingly. If `weights/damage_unet.onnx` or `eval/test_metrics.json` is missing, the API falls back to `"untrained_architecture_demo"` mode (deterministic seeded weights, placeholder outputs).

**`model_status` / `is_trained` safety gate:** The FastAPI `/api/analyze/damage` endpoint sets `model_status = "trained"` and `is_trained = True` only when `_is_trained()` returns True — both of the following must exist:
- `weights/damage_unet.onnx` exported from a trained checkpoint, and
- `eval/test_metrics.json` with `is_smoke == False` (held-out evaluation on unseen events).

Otherwise `"untrained_architecture_demo"` is returned and `is_trained = False`.

**Unvalidated heuristics:** The flooded / vegetation-loss masks use hard-coded thresholds (`post_ndwi > 0.10` and `delta_ndwi > 0.05` for flooding; `delta_ndvi < -0.10` and `pre_ndvi > 0.2` for vegetation loss). These are unvalidated rule-of-thumb thresholds, not benchmarks measured against a labeled dataset. See the threshold sweep below for real sensitivity numbers on the bundled sample.

## Bundled Test Data

| File | Scene ID | Date | Cloud Cover |
|---|---|---:|---:|
| `samples/sentinel_pre.tif` | `S2B_44QMD_20240429_0_L2A` | 2024-04-29 | 0.003% |
| `samples/sentinel_post.tif` | `S2A_44QMD_20241001_0_L2A` | 2024-10-01 | 15.58% |

## Verified Output (Bundled Sentinel-2 Pair — spectral metrics only)

| Metric | Value |
|---|---:|
| Pixel resolution / area | 10 m × 10 m (0.0001 km² per pixel) |
| Flooded area | 1.7138 km² (17,138 px) |
| Vegetation loss area | 4.2647 km² (42,647 px) |
| Mean ΔNDVI | -0.0352 |
| Mean ΔNDWI | +0.1014 |

ONNX CPU inference latency is reported per request (~425–509 ms on the bundled sample) and reflects the trained v1 baseline model (moderate mIoU; see honest positioning).

## Threshold Sweep — Bundled Sentinel-2 Pair (real numbers)

Run `python scripts/threshold_sweep.py` to regenerate. All values computed from real pixel data in `samples/sentinel_pre.tif` and `samples/sentinel_post.tif`.

| Flood NDWI threshold | Vegetation loss NDVI threshold | Flooded px | Flooded area (km²) | Veg-loss px | Veg-loss area (km²) |
|---|---|---|---|---|---|
| 0.05 | 0.05 | 23,377 | 2.3377 | 53,579 | 5.3579 |
| 0.05 | 0.10 | 23,377 | 2.3377 | 42,627 | 4.2627 |
| 0.05 | 0.15 | 23,377 | 2.3377 | 34,906 | 3.4906 |
| 0.10 | 0.05 | 17,128 | 1.7128 | 53,579 | 5.3579 |
| 0.10 | 0.10 | 17,128 | 1.7128 | 42,627 | 4.2627 |
| 0.10 | 0.15 | 17,128 | 1.7128 | 34,906 | 3.4906 |
| 0.15 | 0.05 | 15,586 | 1.5586 | 53,579 | 5.3579 |
| 0.15 | 0.10 | 15,586 | 1.5586 | 42,627 | 4.2627 |
| 0.15 | 0.15 | 15,586 | 1.5586 | 34,906 | 3.4906 |

## Training the Damage Model (xView2, Kaggle / Colab T4)

The bundled ONNX weights (`weights/damage_unet.onnx`) are a trained v1 baseline. To train or retrain a damage-detection model:

### 1. Get labeled data (xView2 building damage)

Download the public [xView2](https://xview2.dataset/) Tier 1 training set (pre/post satellite pairs + per-building damage labels: no-damage, minor, major, destroyed). Organize as:

```
data/xview2/
  train/images/   # pre_*.png / post_*.png
  train/labels/   # damage_mask_*.png (uint8, 0=background, 1..4)
  val/images/
  val/labels/
  test/images/    # held-out events (no event overlap with train/val)
  test/labels/
```

Split by **disaster event**, not by image, to avoid leakage.

### 2. Train locally (smoke test, CPU, ~10 min)

```powershell
python ml/train.py --data-dir data/xview2 --epochs 2 --batch 2 --smoke
```

Writes smoke checkpoint, metrics, and smoke ONNX strictly to `runs/smoke/`. Never touches `weights/damage_unet.onnx`. Does **not** flip `model_status` to trained.

### 3. Train for real (Kaggle / Colab T4 GPU)

```powershell
python ml/train.py --data-dir data/xview2 --epochs 20 --batch 4 --lr 1e-4 --out runs/train
```

Saves `runs/train/best.pt` (best val mIoU), `last.pt`, `metrics.json`, then exports trained ONNX to `weights/damage_unet.onnx` via `ml/export_onnx.py --checkpoint runs/train/best.pt`.

### 4. Evaluate on held-out test set

```powershell
python ml/eval.py --data-dir data/xview2 --model weights/damage_unet.onnx --size 256 --out eval
```

Writes `eval/test_metrics.json` (`is_smoke == False`). This is the gate: once both `weights/damage_unet.onnx` (trained) and `eval/test_metrics.json` exist, `/api/analyze/damage` reports `model_status = "trained"`.

### Verified local environment (this workspace)

| Component | Verified value |
|---|---|
| Python | 3.14.2 |
| torch | 2.11.0+cpu |
| onnxruntime | 1.32.0 |
| rasterio | 1.5.0 |
| fastapi | 0.115.5 |
| pytest | 9.2.0 |

`requirements.txt` pins are kept as-is; versions above match the installed environment. Do not downgrade unless a package is broken or missing.

## Quickstart (PowerShell)

### Backend setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python ml/export_onnx.py
pytest -v tests/test_pipeline.py
uvicorn backend.main:app --reload --port 8000
```

### Frontend setup

```powershell
cd frontend
npm install
npm run dev
```

### Fetch a new Sentinel-2 pair

```powershell
python ml/fetch_sentinel_sample.py --post-start 2024-09-01 --post-end 2024-10-31 --max-cloud 45
```

## Repository Layout

- `backend/` - FastAPI app, spectral analysis, ONNX inference wrapper
- `ml/` - model definition and ONNX export/fetch utilities
- `frontend/` - React + Vite + Leaflet dashboard
- `samples/` - bundled sample GeoTIFFs
- `tests/` - pytest pipeline/API tests
- `experiments/` - archived prototypes / legacy reference code
- `docs/` - documentation assets (dashboard screenshot)
- `scripts/` - standalone utilities (threshold sweep)

## License

GeoSight's original code is provided under the MIT License (see `LICENSE.md`). Third-party components retain their own licenses: the `LICENSE.md` file also reproduces the xView2-baseline (CMU, BSD-3) notice for reference only, because portions of the damage-model architecture were derived from that baseline. The xView2-baseline text does **not** license GeoSight itself.
