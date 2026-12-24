# GeoSight

GeoSight is a Sentinel-2 spectral analysis and geospatial visualization dashboard for flood and change detection. It combines a FastAPI backend, Rasterio-based spectral processing, ONNX Runtime inference, and a React + Leaflet frontend (Esri World Imagery basemap).

![GeoSight dashboard](docs/dashboard.png)

## What It Does

- **Radiometric spectral engine (real calculations):** Loads 4-band Sentinel-2 L2A GeoTIFFs (`red`, `green`, `blue`, `nir`), applies L2A reflectance scaling (`DN * 0.0001`), computes true radiometric `NDVI = (NIR - Red) / (NIR + Red + 1e-8)` and `NDWI = (Green - NIR) / (Green + NIR + 1e-8)`, derives pre/post deltas (`ΔNDVI`, `ΔNDWI`), and calculates flooded / vegetation-loss areas from raster pixel resolution.
- **FastAPI endpoints:** Serves analysis APIs (`/api/health`, `/api/samples`, `/api/analyze/spectral`, `/api/analyze/damage`) with WGS84 bounds for map overlay alignment.
- **React + Leaflet dashboard:** Dark geospatial UI with dataset selection/upload, Esri World Imagery basemap, layer toggles, opacity control, damage polygon popups, and telemetry KPIs.
- **ONNX Siamese U-Net integration demo:** Loads a PyTorch-exported Siamese U-Net via ONNX Runtime to run an end-to-end pre/post inference pipeline (5-class mask, GeoJSON polygons, per-class pixel counts, latency). The bundled weights are **untrained** — see the honest note below.

## Honest Positioning (read before citing results)

**Verified / real:** The Sentinel-2 spectral metrics (NDVI, NDWI, deltas, flooded and vegetation-loss areas) are genuine radiometric calculations computed from actual band values and geotransform pixel area, with pixel-level alignment checks.

**NOT a trained damage-detection model:** `weights/damage_unet.onnx` is exported from deterministically seeded (untrained) weights. No labeled damage-detection training has been performed. With the bundled sample, the untrained model assigns all pixels to `no-damage`. The ONNX path is an **integration / architecture demo** that proves the pre→post→ONNX→mask→GeoJSON pipeline works end-to-end; its outputs are placeholder inference and must not be interpreted as real building-damage results.

**Unvalidated heuristics:** The flooded / vegetation-loss masks use hard-coded thresholds (`post_ndwi > 0.10` and `delta_ndwi > 0.05` for flooding; `delta_ndvi < -0.10` and `pre_ndvi > 0.2` for vegetation loss). These are unvalidated rule-of-thumb thresholds, not benchmarks measured against a labeled dataset.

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

ONNX CPU inference latency is reported per request (~425–509 ms on the bundled sample) but reflects the untrained demo model.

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

## License

GeoSight's original code is provided under the MIT License (see `LICENSE.md`). Third-party components retain their own licenses: the `LICENSE.md` file also reproduces the xView2-baseline (CMU, BSD-3) notice for reference only, because portions of the damage-model architecture were derived from that baseline. The xView2-baseline text does **not** license GeoSight itself.
