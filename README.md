# GeoSight

GeoSight is a geospatial damage-intelligence dashboard for Sentinel-2 flood and change analysis. It combines a FastAPI backend, Rasterio-based spectral processing, ONNX Runtime inference, and a React + Leaflet frontend (Esri World Imagery basemap).

![GeoSight dashboard](docs/dashboard.png)

## What It Does

- **Radiometric spectral engine (real calculations):** Loads 4-band Sentinel-2 L2A GeoTIFFs (`red`, `green`, `blue`, `nir`), applies L2A reflectance scaling (`DN * 0.0001`), computes true radiometric `NDVI = (NIR - Red) / (NIR + Red + 1e-8)` and `NDWI = (Green - NIR) / (Green + NIR + 1e-8)`, derives pre/post deltas (`ΔNDVI`, `ΔNDWI`), and calculates flooded / vegetation-loss areas from raster pixel resolution.
- **ONNX Siamese U-Net pipeline:** Runs a PyTorch-exported Siamese U-Net (ONNX Runtime) on aligned pre/post RGB inputs to produce a 5-class damage mask (`background`, `no-damage`, `minor-damage`, `major-damage`, `destroyed`), GeoJSON polygons, per-class pixel counts, and inference latency (ms).
- **FastAPI endpoints:** Serves analysis APIs (`/api/health`, `/api/samples`, `/api/analyze/spectral`, `/api/analyze/damage`) with WGS84 bounds for map overlay alignment.
- **React + Leaflet dashboard:** Dark geospatial UI with dataset selection/upload, Esri World Imagery basemap, layer toggles, opacity control, damage polygon popups, and telemetry KPIs.

## Honest Note on Model Weights

- **Sentinel-2 spectral metrics are real radiometric calculations** (computed from the actual Sentinel-2 band values and geotransform pixel area).
- **`weights/damage_unet.onnx` currently uses deterministic seeded (untrained) weights** for end-to-end validation and CPU latency profiling. With the bundled sample, the exported untrained model assigns all **262,144 pixels** to `no-damage` (no real building-damage training has been performed yet).

## Bundled Test Data

| File | Scene ID | Date | Cloud Cover |
|---|---|---:|---:|
| `samples/sentinel_pre.tif` | `S2B_44QMD_20240429_0_L2A` | 2024-04-29 | 0.003% |
| `samples/sentinel_post.tif` | `S2A_44QMD_20241001_0_L2A` | 2024-10-01 | 15.58% |

## Verified Output (Bundled Sentinel-2 Pair)

| Metric | Value |
|---|---:|
| Pixel resolution / area | 10 m × 10 m (0.0001 km² per pixel) |
| Flooded area | 1.7138 km² (17,138 px) |
| Vegetation loss area | 4.2647 km² (42,647 px) |
| Mean ΔNDVI | -0.0352 |
| Mean ΔNDWI | +0.1014 |
| ONNX CPU inference latency | ~425–509 ms |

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
