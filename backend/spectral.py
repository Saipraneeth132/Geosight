from __future__ import annotations

import base64
import io
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds

logger = logging.getLogger(__name__)

# Sentinel-2 L2A surface reflectance scaling factor.
S2_SCALE = 0.0001

INDEX_RANGE = (-1.0, 1.0)

EXPECTED_BAND_NAMES = ["red", "green", "blue", "nir"]


def _to_float_reflectance(arr: np.ndarray) -> np.ndarray:
    """Scale Sentinel-2 L2A DN values to reflectance (0-1-ish)."""
    data = arr.astype(np.float32) * S2_SCALE
    # Clamp obvious nodata/invalid extremes conservatively.
    return np.clip(data, 0.0, 1.5)


def compute_wgs84_bounds(meta: dict[str, Any]) -> list[list[float]]:
    """Return Leaflet-style WGS84 bounds [[south, west], [north, east]]."""
    if not meta.get("crs"):
        raise ValueError("Cannot compute WGS84 bounds: GeoTIFF CRS is missing.")

    left, bottom, right, top = meta["bounds"]
    west, south, east, north = transform_bounds(meta["crs"], "EPSG:4326", left, bottom, right, top, densify_pts=21)
    return [[float(south), float(west)], [float(north), float(east)]]


def load_multiband_geotiff(path: str | Path) -> dict[str, Any]:
    """Load a 4-band GeoTIFF and return bands, metadata, and reflectance arrays."""
    path = Path(path)
    with rasterio.open(path) as src:
        data = src.read()  # (bands, H, W)
        if data.shape[0] < 4:
            raise ValueError(f"Expected at least 4 bands (red,green,blue,nir), got {data.shape[0]} in {path}")
        descriptions = [d.lower() if isinstance(d, str) else None for d in (src.descriptions or ())]
        transform = src.transform
        nodata = src.nodata
        meta = {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": str(data.dtype),
            "crs": str(src.crs) if src.crs else None,
            "transform": [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f],
            "resolution": [abs(transform.a), abs(transform.e)],
            "bounds": [src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top],
            "descriptions": descriptions,
            "nodata": nodata,
        }
        meta["bounds_wgs84"] = compute_wgs84_bounds(meta)

    # Band-order resolution: honor explicit band descriptions; otherwise fall back
    # to position (band 1=red, 2=green, 3=blue, 4=nir) and log the assumption.
    if descriptions[:4] == EXPECTED_BAND_NAMES:
        band_order = "descriptions"
        red, green, blue, nir = data[0], data[1], data[2], data[3]
    else:
        band_order = "positional-fallback"
        logger.warning(
            "Band descriptions %r do not match %r; assuming positional order "
            "(band1=red, band2=green, band3=blue, band4=nir) for %s. "
            "Verify band order before interpreting indices.",
            descriptions,
            EXPECTED_BAND_NAMES,
            path,
        )
        red, green, blue, nir = data[0], data[1], data[2], data[3]

    # Apply nodata mask: where nodata is set, force reflectance to NaN so indices
    # exclude invalid pixels rather than treating them as real values.
    nodata_mask = None
    if nodata is not None:
        nodata_mask = (data[:4] == nodata).any(axis=0)

    def _apply_nodata(arr: np.ndarray) -> np.ndarray:
        out = _to_float_reflectance(arr)
        if nodata_mask is not None:
            out = np.where(nodata_mask, np.nan, out)
        return out

    return {
        "meta": meta,
        "band_order": band_order,
        "red": _apply_nodata(red),
        "green": _apply_nodata(green),
        "blue": _apply_nodata(blue),
        "nir": _apply_nodata(nir),
    }


def compute_ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    ndvi = (nir - red) / (nir + red + eps)
    return np.clip(ndvi, -1.0, 1.0).astype(np.float32)


def compute_ndwi(green: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    ndwi = (green - nir) / (green + nir + eps)
    return np.clip(ndwi, -1.0, 1.0).astype(np.float32)


def _pixel_area_sq_km(meta: dict[str, Any]) -> float:
    xres, yres = meta["resolution"]
    return (abs(xres) * abs(yres)) / 1_000_000.0


def _mask_area_sq_km(mask: np.ndarray, meta: dict[str, Any]) -> float:
    return float(np.count_nonzero(mask) * _pixel_area_sq_km(meta))


def _safe_stats(arr: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(arr)
    if not np.any(finite):
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    values = arr[finite]
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def _colorize_index(
    index: np.ndarray,
    cmap: str = "rdylgn",
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> np.ndarray:
    """Colorize a scalar index array into an RGBA uint8 image."""
    arr = np.clip(index.astype(np.float32), vmin, vmax)
    norm = (arr - vmin) / (vmax - vmin + 1e-8)
    # Simple built-in colormaps to avoid matplotlib dependency.
    if cmap == "rdylgn":
        # red (low) -> yellow (mid) -> green (high)
        r = np.where(norm < 0.5, 255.0, 255.0 * (1.0 - (norm - 0.5) * 2.0))
        g = np.where(norm < 0.5, 255.0 * (norm * 2.0), 255.0)
        b = np.where(norm < 0.5, 60.0 * (1.0 - norm * 2.0), 60.0 * ((norm - 0.5) * 2.0))
    elif cmap == "blues":
        # light -> deep blue
        r = 255.0 * (1.0 - 0.85 * norm)
        g = 255.0 * (1.0 - 0.55 * norm)
        b = 255.0 * (1.0 - 0.10 * norm) * 0.4 + 255.0 * 0.6
        # Better-looking blue ramp
        r = 230.0 * (1.0 - norm) + 20.0 * norm
        g = 245.0 * (1.0 - norm) + 90.0 * norm
        b = 255.0 * (1.0 - norm * 0.15)
    elif cmap == "flood":
        # transparent-ish blue for positive values, amber for negative
        r = np.where(norm >= 0.5, 30.0, 220.0)
        g = np.where(norm >= 0.5, 100.0 + 80.0 * (norm - 0.5) * 2.0, 170.0 * norm * 2.0)
        b = np.where(norm >= 0.5, 255.0, 40.0)
    elif cmap == "loss":
        # green for gain, red/magenta for loss
        r = np.where(norm <= 0.5, 255.0 * (1.0 - norm * 2.0) * 0.3, 255.0)
        g = np.where(norm <= 0.5, 180.0, 220.0 * (1.0 - (norm - 0.5) * 2.0))
        b = np.where(norm <= 0.5, 60.0, 60.0)
    else:
        gray = norm * 255.0
        r = g = b = gray

    alpha = np.full_like(r, 220.0)
    rgba = np.stack([r, g, b, alpha], axis=-1)
    return np.clip(rgba, 0, 255).astype(np.uint8)


def _mask_overlay(mask: np.ndarray, color: tuple[int, int, int, int]) -> np.ndarray:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask] = np.array(color, dtype=np.uint8)
    return rgba


def encode_png_base64(rgba: np.ndarray) -> str:
    if rgba.ndim != 3 or rgba.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3/4 image, got shape {rgba.shape}")
    mode = "RGBA" if rgba.shape[2] == 4 else "RGB"
    image = Image.fromarray(rgba.astype(np.uint8), mode=mode)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rgb_preview(scene: dict[str, Any]) -> np.ndarray:
    rgb = np.stack([scene["red"], scene["green"], scene["blue"]], axis=-1)
    # Simple percentile stretch for visualization.
    lo = np.percentile(rgb, 2)
    hi = np.percentile(rgb, 98)
    if hi <= lo:
        hi = lo + 1.0
    stretched = np.clip((rgb - lo) / (hi - lo), 0, 1)
    return (stretched * 255).astype(np.uint8)


def threshold_sweep(
    pre_path: str | Path,
    post_path: str | Path,
    flood_thresholds: tuple[float, ...] = (0.05, 0.10, 0.15),
    vegetation_thresholds: tuple[float, ...] = (0.05, 0.10, 0.15),
) -> list[dict[str, Any]]:
    """Compute flooded / vegetation-loss area at each threshold combination.

    Returns a list of dicts, one per (flood_ndwi_threshold,
    vegetation_loss_threshold) pair, with real pixel counts and areas.
    Existing analyze_spectral_pair defaults are unchanged.
    """
    pre = load_multiband_geotiff(pre_path)
    post = load_multiband_geotiff(post_path)

    for key in ("width", "height", "crs", "transform", "resolution"):
        if pre["meta"][key] != post["meta"][key]:
            raise ValueError(
                f"Pre/post metadata mismatch for {key}: {pre['meta'][key]} != {post['meta'][key]}"
            )

    pre_ndvi = compute_ndvi(pre["nir"], pre["red"])
    post_ndvi = compute_ndvi(post["nir"], post["red"])
    pre_ndwi = compute_ndwi(pre["green"], pre["nir"])
    post_ndwi = compute_ndwi(post["green"], post["nir"])

    delta_ndvi = (post_ndvi - pre_ndvi).astype(np.float32)
    delta_ndwi = (post_ndwi - pre_ndwi).astype(np.float32)

    pixel_area_sq_km = _pixel_area_sq_km(pre["meta"])
    results = []
    for f_thr in flood_thresholds:
        for v_thr in vegetation_thresholds:
            flooded_mask = (post_ndwi > f_thr) & (delta_ndwi > 0.05)
            vegetation_loss_mask = (delta_ndvi < -v_thr) & (pre_ndvi > 0.2)
            flooded_px = int(np.count_nonzero(flooded_mask))
            veg_px = int(np.count_nonzero(vegetation_loss_mask))
            results.append(
                {
                    "flood_ndwi_threshold": f_thr,
                    "vegetation_loss_threshold": v_thr,
                    "flooded_pixel_count": flooded_px,
                    "flooded_area_sq_km": round(flooded_px * pixel_area_sq_km, 4),
                    "vegetation_loss_pixel_count": veg_px,
                    "vegetation_loss_area_sq_km": round(veg_px * pixel_area_sq_km, 4),
                }
            )
    return results


def analyze_spectral_pair(
    pre_path: str | Path,
    post_path: str | Path,
    flood_ndwi_threshold: float = 0.10,
    vegetation_loss_threshold: float = 0.10,
) -> dict[str, Any]:
    """Analyze pre/post Sentinel-2 scenes and return indices, masks, areas, and overlays."""
    pre = load_multiband_geotiff(pre_path)
    post = load_multiband_geotiff(post_path)

    # Validate full geospatial alignment: dimensions, CRS, transform, and resolution.
    # Checking only width/height/CRS is insufficient: two rasters can share those yet
    # be offset by a fraction of a pixel or differ in resolution, which silently
    # corrupts pixel-wise delta indices.
    for key in ("width", "height", "crs"):
        if pre["meta"][key] != post["meta"][key]:
            raise ValueError(
                f"Pre/post metadata mismatch for {key}: {pre['meta'][key]} != {post['meta'][key]}"
            )
    if pre["meta"]["transform"] != post["meta"]["transform"]:
        raise ValueError(
            "Pre/post geotransform mismatch: rasters are not pixel-aligned. "
            f"pre={pre['meta']['transform']}, post={post['meta']['transform']}"
        )
    if pre["meta"]["resolution"] != post["meta"]["resolution"]:
        raise ValueError(
            f"Pre/post resolution mismatch: {pre['meta']['resolution']} != {post['meta']['resolution']}"
        )

    # Log the band-order resolution used for each scene (transparency for provenance).
    logger.info("pre band_order=%s descriptions=%s", pre["band_order"], pre["meta"]["descriptions"])
    logger.info("post band_order=%s descriptions=%s", post["band_order"], post["meta"]["descriptions"])

    # Nodata-aware index computation: nodata pixels (NaN) propagate to NaN indices
    # and are excluded from statistics and masks.
    pre_ndvi = compute_ndvi(pre["nir"], pre["red"])
    post_ndvi = compute_ndvi(post["nir"], post["red"])
    pre_ndwi = compute_ndwi(pre["green"], pre["nir"])
    post_ndwi = compute_ndwi(post["green"], post["nir"])

    delta_ndvi = (post_ndvi - pre_ndvi).astype(np.float32)  # negative = vegetation loss
    delta_ndwi = (post_ndwi - pre_ndwi).astype(np.float32)  # positive = water gain

    # Masks based on change and post-condition to reduce false positives.
    # NaN (nodata) comparisons yield False, so invalid pixels are excluded automatically.
    flooded_mask = (post_ndwi > flood_ndwi_threshold) & (delta_ndwi > 0.05)
    vegetation_loss_mask = (delta_ndvi < -vegetation_loss_threshold) & (pre_ndvi > 0.2)

    pixel_area_sq_km = _pixel_area_sq_km(pre["meta"])
    flooded_area_sq_km = _mask_area_sq_km(flooded_mask, pre["meta"])
    vegetation_loss_area_sq_km = _mask_area_sq_km(vegetation_loss_mask, pre["meta"])

    pre_rgb = _rgb_preview(pre)
    post_rgb = _rgb_preview(post)

    overlays = {
        "pre_rgb_png_base64": encode_png_base64(pre_rgb),
        "post_rgb_png_base64": encode_png_base64(post_rgb),
        "pre_ndvi_png_base64": encode_png_base64(_colorize_index(pre_ndvi, cmap="rdylgn")),
        "post_ndvi_png_base64": encode_png_base64(_colorize_index(post_ndvi, cmap="rdylgn")),
        "pre_ndwi_png_base64": encode_png_base64(_colorize_index(pre_ndwi, cmap="blues")),
        "post_ndwi_png_base64": encode_png_base64(_colorize_index(post_ndwi, cmap="blues")),
        "delta_ndvi_png_base64": encode_png_base64(_colorize_index(delta_ndvi, cmap="rdylgn")),
        "delta_ndwi_png_base64": encode_png_base64(_colorize_index(delta_ndwi, cmap="blues")),
        "flood_mask_png_base64": encode_png_base64(
            _mask_overlay(flooded_mask, (30, 120, 255, 170))
        ),
        "vegetation_loss_mask_png_base64": encode_png_base64(
            _mask_overlay(vegetation_loss_mask, (220, 60, 40, 170))
        ),
    }

    return {
        "pre": pre["meta"],
        "post": post["meta"],
        "bounds": pre["meta"]["bounds_wgs84"],
        "summary": {
            "pixel_area_sq_km": pixel_area_sq_km,
            "pixel_resolution_m": pre["meta"]["resolution"],
            "flooded_area_sq_km": flooded_area_sq_km,
            "vegetation_loss_area_sq_km": vegetation_loss_area_sq_km,
            "flooded_pixel_count": int(np.count_nonzero(flooded_mask)),
            "vegetation_loss_pixel_count": int(np.count_nonzero(vegetation_loss_mask)),
            "thresholds": {
                "flood_ndwi_threshold": flood_ndwi_threshold,
                "vegetation_loss_threshold": vegetation_loss_threshold,
            },
        },
        "indices": {
            "pre_ndvi": _safe_stats(pre_ndvi),
            "post_ndvi": _safe_stats(post_ndvi),
            "pre_ndwi": _safe_stats(pre_ndwi),
            "post_ndwi": _safe_stats(post_ndwi),
            "delta_ndvi": _safe_stats(delta_ndvi),
            "delta_ndwi": _safe_stats(delta_ndwi),
        },
        "overlays": overlays,
        # Internal arrays are useful for tests/internal callers; API can omit if desired.
        "arrays": {
            "pre_ndvi": pre_ndvi,
            "post_ndvi": post_ndvi,
            "pre_ndwi": pre_ndwi,
            "post_ndwi": post_ndwi,
            "delta_ndvi": delta_ndvi,
            "delta_ndwi": delta_ndwi,
            "flooded_mask": flooded_mask,
            "vegetation_loss_mask": vegetation_loss_mask,
        },
    }
