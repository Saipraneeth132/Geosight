from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from fastapi.testclient import TestClient

from backend.main import app
from backend.spectral import analyze_spectral_pair, compute_ndvi, compute_ndwi
from ml.export_onnx import export_to_onnx

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "samples"
PRE_TIF = SAMPLES_DIR / "sentinel_pre.tif"
POST_TIF = SAMPLES_DIR / "sentinel_post.tif"


def test_sentinel_samples_exist():
    assert PRE_TIF.exists(), f"Missing sample: {PRE_TIF}"
    assert POST_TIF.exists(), f"Missing sample: {POST_TIF}"


def test_ndvi_ndwi_bounds_and_shape():
    result = analyze_spectral_pair(PRE_TIF, POST_TIF)
    arrays = result["arrays"]

    for name in ["pre_ndvi", "post_ndvi", "pre_ndwi", "post_ndwi", "delta_ndvi", "delta_ndwi"]:
        arr = arrays[name]
        assert arr.shape == (512, 512), f"{name} unexpected shape: {arr.shape}"
        assert np.isfinite(arr).all(), f"{name} contains non-finite values"
        if name.startswith("delta_"):
            assert arr.min() >= -2.0 and arr.max() <= 2.0
        else:
            assert arr.min() >= -1.0 - 1e-6 and arr.max() <= 1.0 + 1e-6, (
                f"{name} out of bounds: min={arr.min()}, max={arr.max()}"
            )

    # Explicit formula sanity check on controlled values.
    nir = np.array([[0.5, 0.2]], dtype=np.float32)
    red = np.array([[0.1, 0.2]], dtype=np.float32)
    green = np.array([[0.3, 0.4]], dtype=np.float32)
    ndvi = compute_ndvi(nir, red)
    ndwi = compute_ndwi(green, nir)
    expected_ndvi = (nir - red) / (nir + red + 1e-8)
    expected_ndwi = (green - nir) / (green + nir + 1e-8)
    assert np.allclose(ndvi, expected_ndvi, atol=1e-6)
    assert np.allclose(ndwi, expected_ndwi, atol=1e-6)
    assert np.all(ndvi >= -1.0) and np.all(ndvi <= 1.0)
    assert np.all(ndwi >= -1.0) and np.all(ndwi <= 1.0)


def test_flooded_area_math_matches_pixel_resolution():
    result = analyze_spectral_pair(PRE_TIF, POST_TIF)
    summary = result["summary"]
    arrays = result["arrays"]

    with rasterio.open(PRE_TIF) as src:
        xres, yres = src.res
        width, height = src.width, src.height

    pixel_area_sq_km = (abs(xres) * abs(yres)) / 1_000_000.0
    assert np.isclose(summary["pixel_area_sq_km"], pixel_area_sq_km)

    flooded_pixels = int(np.count_nonzero(arrays["flooded_mask"]))
    veg_loss_pixels = int(np.count_nonzero(arrays["vegetation_loss_mask"]))

    assert summary["flooded_pixel_count"] == flooded_pixels
    assert summary["vegetation_loss_pixel_count"] == veg_loss_pixels
    assert np.isclose(summary["flooded_area_sq_km"], flooded_pixels * pixel_area_sq_km)
    assert np.isclose(summary["vegetation_loss_area_sq_km"], veg_loss_pixels * pixel_area_sq_km)

    # For the known 10m Sentinel-2 sample, this should be exact.
    assert np.isclose(xres, 10.0)
    assert np.isclose(yres, 10.0)
    assert width == 512 and height == 512
    assert np.isclose(pixel_area_sq_km, 0.0001)  # 100 sq m = 0.0001 sq km


def test_onnx_export_and_inference_shapes(tmp_path: Path):
    model_path = tmp_path / "damage_unet.onnx"
    exported = export_to_onnx(model_path, height=256, width=256, seed=42)
    assert exported.exists()
    assert exported.stat().st_size > 0

    # Import here so test collection does not fail if onnxruntime isn't available during minimal env checks.
    from backend.inference import DamageONNXInference

    engine = DamageONNXInference(exported)
    result = engine.predict(PRE_TIF, POST_TIF, image_size=256)

    mask = result["mask"]
    assert mask.shape == (512, 512)
    assert mask.dtype == np.uint8
    assert int(mask.min()) >= 0 and int(mask.max()) <= 4

    counts = result["per_class_pixel_counts"]
    assert set(counts.keys()) == {"background", "no-damage", "minor-damage", "major-damage", "destroyed"}
    assert sum(counts.values()) == 512 * 512
    assert result["total_building_pixels"] == sum(v for k, v in counts.items() if k != "background")
    assert result["inference_latency_ms"] >= 0.0

    geojson = result["geojson"]
    assert geojson["type"] == "FeatureCollection"
    assert isinstance(geojson["features"], list)
    for feat in geojson["features"]:
        assert feat["type"] == "Feature"
        assert feat["properties"]["class_name"] in {
            "no-damage",
            "minor-damage",
            "major-damage",
            "destroyed",
        }
        assert "geometry" in feat


def test_api_health_and_samples_endpoints():
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    samples = client.get("/api/samples")
    assert samples.status_code == 200
    payload = samples.json()
    assert "pairs" in payload
    assert any(pair["pre"] == "sentinel_pre.tif" and pair["post"] == "sentinel_post.tif" for pair in payload["pairs"])


def test_api_spectral_and_damage_endpoints_with_bundled_samples():
    client = TestClient(app)

    spectral = client.post("/api/analyze/spectral", data={"sample_id": "sentinel"})
    assert spectral.status_code == 200
    spectral_payload = spectral.json()
    assert spectral_payload["status"] == "ok"
    assert spectral_payload["analysis"] == "spectral"
    summary = spectral_payload["result"]["summary"]
    assert "flooded_area_sq_km" in summary
    assert "vegetation_loss_area_sq_km" in summary
    assert summary["pixel_resolution_m"] == [10.0, 10.0]
    assert "pre_ndvi_png_base64" in spectral_payload["result"]["overlays"]

    damage = client.post("/api/analyze/damage", data={"sample_id": "sentinel"})
    assert damage.status_code == 200
    damage_payload = damage.json()
    assert damage_payload["status"] == "ok"
    assert damage_payload["analysis"] == "damage"
    damage_result = damage_payload["result"]
    assert damage_result["inference_latency_ms"] >= 0.0
    assert "damage_mask_png_base64" in damage_result
    assert damage_result["geojson"]["type"] == "FeatureCollection"
    assert set(damage_result["per_class_pixel_counts"].keys()) == {
        "background",
        "no-damage",
        "minor-damage",
        "major-damage",
        "destroyed",
    }
