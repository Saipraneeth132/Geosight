from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import rasterio
from PIL import Image
from rasterio import features
from rasterio.transform import Affine
from rasterio.warp import transform_bounds, transform_geom

from backend.spectral import encode_png_base64

# Class mapping required by spec.
CLASS_NAMES = {
    0: "background",
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed",
}

# Visualization colors (RGBA)
CLASS_COLORS = {
    0: (0, 0, 0, 0),
    1: (46, 204, 113, 160),
    2: (241, 196, 15, 170),
    3: (230, 126, 34, 180),
    4: (231, 76, 60, 200),
}


def _load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an RGB image from GeoTIFF/PNG/JPG as HxWx3 uint8."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            data = src.read()
            descriptions = [str(d).lower() if d else "" for d in (src.descriptions or ())]
            if src.count >= 3:
                # Prefer explicit RGB bands when present.
                if descriptions[:3] == ["red", "green", "blue"]:
                    rgb = np.stack([data[0], data[1], data[2]], axis=-1)
                else:
                    rgb = np.stack([data[0], data[1], data[2]], axis=-1)
            else:
                raise ValueError(f"Expected >=3 bands for RGB image: {path}")
        return _stretch_to_uint8(rgb)
    else:
        img = Image.open(path).convert("RGB")
        return np.array(img, dtype=np.uint8)


def compute_wgs84_bounds_from_raster(path: str | Path) -> list[list[float]] | None:
    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    with rasterio.open(path) as src:
        if src.crs is None:
            return None
        west, south, east, north = transform_bounds(
            src.crs, "EPSG:4326", *src.bounds, densify_pts=21
        )
    return [[float(south), float(west)], [float(north), float(east)]]


def _load_rgb_with_transform(path: str | Path) -> tuple[np.ndarray, Affine | None, str | None]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            data = src.read()
            descriptions = [str(d).lower() if d else "" for d in (src.descriptions or ())]
            if descriptions[:3] == ["red", "green", "blue"]:
                rgb = np.stack([data[0], data[1], data[2]], axis=-1)
            else:
                rgb = np.stack([data[0], data[1], data[2]], axis=-1)
            return _stretch_to_uint8(rgb), src.transform, (str(src.crs) if src.crs else None)
    rgb = _load_rgb_image(path)
    return rgb, None, None


def _stretch_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 array, got {arr.shape}")
    out = np.zeros_like(arr, dtype=np.uint8)
    for i in range(3):
        band = arr[:, :, i]
        lo = np.percentile(band, 2)
        hi = np.percentile(band, 98)
        if hi <= lo:
            hi = lo + 1.0
        out[:, :, i] = np.clip((band - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return out


def preprocess_rgb(rgb: np.ndarray, size: int = 256) -> tuple[np.ndarray, tuple[int, int]]:
    """Resize + normalize RGB to NCHW float32 [0,1]. Returns tensor and original (H,W)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {rgb.shape}")
    orig_h, orig_w = rgb.shape[:2]
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((size, size), Image.BILINEAR)
    arr = np.array(img).astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32), (orig_h, orig_w)


def _softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    logits = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(logits)
    return exp / (np.sum(exp, axis=axis, keepdims=True) + 1e-8)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        rgba[mask == cls] = np.array(color, dtype=np.uint8)
    return rgba


def mask_to_geojson(
    mask: np.ndarray,
    transform: Affine | None = None,
    source_crs: str | None = None,
) -> dict[str, Any]:
    """Extract per-class building damage polygons as GeoJSON FeatureCollection.

    Background (0) is excluded. Geometries are emitted in WGS84 when a source CRS
    is provided (so they align on Leaflet). Otherwise pixel/local coordinates are used.
    """
    features_out = []
    for cls in [1, 2, 3, 4]:
        class_mask = (mask == cls).astype(np.uint8)
        if not np.any(class_mask):
            continue
        shapes = rasterio.features.shapes(class_mask, mask=class_mask, transform=transform)
        for geom, value in shapes:
            if int(value) != 1:
                continue
            out_geom = (
                transform_geom(source_crs, "EPSG:4326", geom, precision=6)
                if source_crs
                else geom
            )
            features_out.append(
                {
                    "type": "Feature",
                    "properties": {
                        "class_id": int(cls),
                        "class_name": CLASS_NAMES[cls],
                    },
                    "geometry": out_geom,
                }
            )
    return {"type": "FeatureCollection", "features": features_out}


class DamageONNXInference:
    def __init__(self, model_path: str | Path, providers: list[str] | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        inputs = self.session.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.output_name = self.session.get_outputs()[0].name

    def predict(
        self,
        pre_path: str | Path,
        post_path: str | Path,
        image_size: int = 256,
    ) -> dict[str, Any]:
        pre_rgb, transform, crs = _load_rgb_with_transform(pre_path)
        post_rgb, post_transform, _ = _load_rgb_with_transform(post_path)
        if pre_rgb.shape[:2] != post_rgb.shape[:2]:
            # Resize post to pre for robustness.
            post_img = Image.fromarray(post_rgb).resize((pre_rgb.shape[1], pre_rgb.shape[0]), Image.BILINEAR)
            post_rgb = np.array(post_img, dtype=np.uint8)
        if transform is None and post_transform is not None:
            transform = post_transform

        pre_tensor, orig_hw = preprocess_rgb(pre_rgb, size=image_size)
        post_tensor, _ = preprocess_rgb(post_rgb, size=image_size)

        # Support either named inputs or positional fallback.
        if len(self.input_names) >= 2:
            ort_inputs = {self.input_names[0]: pre_tensor, self.input_names[1]: post_tensor}
        else:
            ort_inputs = {self.input_names[0]: pre_tensor}

        t0 = time.perf_counter()
        logits = self.session.run([self.output_name], ort_inputs)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = _softmax(logits, axis=1)
        pred_small = np.argmax(probs[0], axis=0).astype(np.uint8)

        # Upsample mask back to original size for reporting/polygons.
        pred_img = Image.fromarray(pred_small, mode="L").resize((orig_hw[1], orig_hw[0]), Image.NEAREST)
        pred_mask = np.array(pred_img, dtype=np.uint8)

        # Scale transform if inference ran on a resized image but georef came from original raster.
        out_transform = transform
        if transform is not None and (orig_hw[0] != image_size or orig_hw[1] != image_size):
            # Transform already maps original pixels; mask is resized back to original, so keep as-is.
            out_transform = transform

        per_class_counts = {CLASS_NAMES[i]: int(np.sum(pred_mask == i)) for i in range(5)}
        total_building_pixels = int(np.sum(pred_mask > 0))

        color_mask = mask_to_color(pred_mask)
        geojson = mask_to_geojson(pred_mask, transform=out_transform, source_crs=crs)
        for feat in geojson["features"]:
            feat["properties"]["crs"] = "EPSG:4326" if crs else None

        bounds = compute_wgs84_bounds_from_raster(pre_path) or compute_wgs84_bounds_from_raster(post_path)

        return {
            "model_path": str(self.model_path),
            "image_size": [orig_hw[1], orig_hw[0]],
            "inference_input_size": [image_size, image_size],
            "inference_latency_ms": round(latency_ms, 3),
            "bounds": bounds,
            "per_class_pixel_counts": per_class_counts,
            "total_building_pixels": total_building_pixels,
            "damage_mask_png_base64": encode_png_base64(color_mask),
            "geojson": geojson,
            "class_names": CLASS_NAMES,
            "mask": pred_mask,  # internal convenience for tests
        }
