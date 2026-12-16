"""
Fetch two Sentinel-2 L2A sample scenes (pre/post) over Vijayawada / Krishna River.

Queries Element84 Earth Search STAC, selects low-cloud scenes, crops a centered
512x512 window of red/green/blue/nir bands, and writes georeferenced 4-band GeoTIFFs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Must be set before rasterio/GDAL opens remote COGs.
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import Window, transform as window_transform

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
# Vijayawada / Krishna River AOI (lon/lat)
DEFAULT_BBOX = [80.55, 16.45, 80.70, 16.58]
BANDS = ["red", "green", "blue", "nir"]
WINDOW_SIZE = 512
MAX_CLOUD_DEFAULT = 15

# Dry-season baseline and post-flood period (Vijayawada/Budameru flooding, Sep 2024).
DEFAULT_PRE_START = "2024-03-01"
DEFAULT_PRE_END = "2024-05-31"
DEFAULT_POST_START = "2024-09-01"
DEFAULT_POST_END = "2024-09-30"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch pre/post Sentinel-2 L2A sample GeoTIFFs.")
    parser.add_argument("--stac-url", default=STAC_URL)
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=DEFAULT_BBOX,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
    )
    parser.add_argument("--max-cloud", type=float, default=MAX_CLOUD_DEFAULT)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--pre-start", default=DEFAULT_PRE_START)
    parser.add_argument("--pre-end", default=DEFAULT_PRE_END)
    parser.add_argument("--post-start", default=DEFAULT_POST_START)
    parser.add_argument("--post-end", default=DEFAULT_POST_END)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "samples",
        help="Directory for output GeoTIFFs (default: <repo>/samples).",
    )
    parser.add_argument("--pre-name", default="sentinel_pre.tif")
    parser.add_argument("--post-name", default="sentinel_post.tif")
    return parser.parse_args()


def date_range(start: str, end: str) -> str:
    return f"{start}T00:00:00Z/{end}T23:59:59Z"


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    return ((min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0)


def search_scenes(client: Client, collection: str, bbox: list[float], dt: str, max_cloud: float):
    search = client.search(
        collections=[collection],
        bbox=bbox,
        datetime=dt,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return list(search.items())


def pick_lowest_cloud(items, label: str):
    if not items:
        raise RuntimeError(
            f"No scenes found for {label}. Try widening the date range or max cloud cover."
        )
    return sorted(items, key=lambda it: (it.properties.get("eo:cloud_cover", 9999), it.datetime))[0]


def get_band_hrefs(item, bands: list[str]) -> list[str]:
    hrefs = []
    for band in bands:
        if band not in item.assets:
            available = ", ".join(sorted(item.assets.keys()))
            raise KeyError(f"Band '{band}' not found in item {item.id}. Available assets: {available}")
        hrefs.append(item.assets[band].href)
    return hrefs


def centered_window(src: rasterio.io.DatasetReader, bbox: list[float], size: int) -> Window:
    lon, lat = bbox_center(bbox)
    transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    x, y = transformer.transform(lon, lat)

    row, col = src.index(x, y)
    col_off = int(col) - size // 2
    row_off = int(row) - size // 2
    window = Window(col_off=col_off, row_off=row_off, width=size, height=size)

    if col_off < 0 or row_off < 0 or col_off + size > src.width or row_off + size > src.height:
        raise ValueError(
            f"Requested {size}x{size} window centered on bbox {bbox} is outside raster bounds "
            f"(width={src.width}, height={src.height}, col_off={col_off}, row_off={row_off})."
        )
    return window


def read_windowed_bands(hrefs: list[str], bands: list[str], bbox: list[float], size: int):
    arrays = []
    ref_profile = None
    ref_transform = None
    ref_crs = None

    for i, (band, href) in enumerate(zip(bands, hrefs)):
        with rasterio.open(href) as src:
            if i == 0:
                window = centered_window(src, bbox, size)
                ref_profile = src.profile.copy()
                ref_transform = window_transform(window, src.transform)
                ref_crs = src.crs
                ref_shape = (src.height, src.width)
            else:
                if src.crs != ref_crs:
                    raise ValueError(f"CRS mismatch for band {band}: {src.crs} != {ref_crs}")
                if (src.height, src.width) != ref_shape:
                    raise ValueError(
                        f"Shape mismatch for band {band}: {(src.height, src.width)} != {ref_shape}"
                    )
                # Recompute equivalent window for safety (same CRS/grid expected for 10m bands).
                band_window = centered_window(src, bbox, size)
                if (band_window.col_off, band_window.row_off) != (window.col_off, window.row_off):
                    raise ValueError(
                        f"Window alignment mismatch for band {band}: {band_window} != {window}"
                    )

            data = src.read(1, window=window)
            if data.shape != (size, size):
                raise ValueError(f"Band {band} produced unexpected shape {data.shape}")
            arrays.append(data)

    assert ref_profile is not None and ref_transform is not None and ref_crs is not None
    stack = np.stack(arrays, axis=0)
    return stack, ref_profile, ref_crs, ref_transform


def write_geotiff(
    out_path: Path,
    data: np.ndarray,
    ref_profile: dict,
    crs,
    transform,
    band_names: list[str],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = ref_profile.copy()
    profile.update(
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
        tiled=True,
        compress="deflate",
        photometric="MINISBLACK",
    )
    # Remove keys that can conflict with GTiff creation.
    for key in ("blockxsize", "blockysize", "interleave"):
        profile.pop(key, None)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = tuple(band_names)


def fetch_and_save(
    label: str,
    item,
    bands: list[str],
    bbox: list[float],
    window_size: int,
    out_path: Path,
) -> None:
    hrefs = get_band_hrefs(item, bands)
    print(f"[{label}] scene={item.id}")
    print(f"[{label}] datetime={item.datetime}")
    print(f"[{label}] cloud_cover={item.properties.get('eo:cloud_cover')}")
    print(f"[{label}] collection={item.collection_id}")

    data, ref_profile, crs, transform = read_windowed_bands(hrefs, bands, bbox, window_size)
    write_geotiff(out_path, data, ref_profile, crs, transform, bands)

    print(f"[{label}] crs={crs}")
    print(f"[{label}] shape={data.shape} (bands,height,width)")
    print(f"[{label}] saved={out_path}")


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    pre_out = out_dir / args.pre_name
    post_out = out_dir / args.post_name

    print(f"STAC: {args.stac_url}")
    print(f"Collection: {args.collection}")
    print(f"BBox: {args.bbox}")
    print(f"Max cloud: {args.max_cloud}")
    print(f"Window: {args.window_size}x{args.window_size}")
    print(f"Bands: {BANDS}")

    client = Client.open(args.stac_url)

    pre_items = search_scenes(
        client,
        args.collection,
        args.bbox,
        date_range(args.pre_start, args.pre_end),
        args.max_cloud,
    )
    post_items = search_scenes(
        client,
        args.collection,
        args.bbox,
        date_range(args.post_start, args.post_end),
        args.max_cloud,
    )

    pre_item = pick_lowest_cloud(pre_items, f"pre ({args.pre_start} to {args.pre_end})")
    post_item = pick_lowest_cloud(post_items, f"post ({args.post_start} to {args.post_end})")

    fetch_and_save("pre", pre_item, BANDS, args.bbox, args.window_size, pre_out)
    fetch_and_save("post", post_item, BANDS, args.bbox, args.window_size, post_out)

    print("Done.")


if __name__ == "__main__":
    main()
