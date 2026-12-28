import cv2
import numpy as np
import rasterio
from rasterio.plot import reshape_as_image
from skimage.util import view_as_blocks
import matplotlib.pyplot as plt
from PIL import Image
import os
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="Legacy image processing demo (archived).")
    p.add_argument(
        "image_path",
        nargs="?",
        default="samples/water_body_100_4band_autonir.tif",
        help="Path to input image (default: samples/water_body_100_4band_autonir.tif).",
    )
    return p.parse_args()


# ------------------------------------------------------------
# AUTO-CONVERT JPG/PNG → TIFF
# ------------------------------------------------------------
def convert_to_tiff(input_path):
    if input_path.lower().endswith((".jpg", ".jpeg", ".png")):
        tiff_path = os.path.splitext(input_path)[0] + ".tif"
        img = Image.open(input_path)
        img.save(tiff_path, format="TIFF")
        print(f"✔ Converted to TIFF: {tiff_path}")
        return tiff_path
    else:
        return input_path


# ------------------------------------------------------------
# 1. UNIVERSAL IMAGE LOADER (JPG, PNG, TIF)
# ------------------------------------------------------------
def load_image(path):
    if path.lower().endswith((".tif", ".tiff")):
        dataset = rasterio.open(path)
        img = dataset.read()
        img = reshape_as_image(img)
        return img, dataset
    else:
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, None


# ------------------------------------------------------------
# 2. IMAGE CLEANING
# ------------------------------------------------------------
def clean_image(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)


# ------------------------------------------------------------
# 3. RESIZE IMAGE
# ------------------------------------------------------------
def resize_image(img, size=(512, 512)):
    return cv2.resize(img, size)


# ------------------------------------------------------------
# 4. NORMALIZE IMAGE (0–1 RANGE)
# ------------------------------------------------------------
def normalize(img):
    return img.astype(np.float32) / 255.0


# ------------------------------------------------------------
# 5. NDVI CALCULATION (safe for RGB images)
# ------------------------------------------------------------
def compute_ndvi(img):
    if img.shape[2] < 4:
        print("⚠ NDVI skipped: No NIR band in this image.")
        return None

    nir = img[:, :, 3].astype(float)
    red = img[:, :, 2].astype(float)
    return (nir - red) / (nir + red + 1e-6)


# ------------------------------------------------------------
# 6. NDWI CALCULATION (safe for RGB images)
# ------------------------------------------------------------
def compute_ndwi(img):
    if img.shape[2] < 4:
        print("⚠ NDWI skipped: No NIR band in this image.")
        return None

    green = img[:, :, 1].astype(float)
    nir = img[:, :, 3].astype(float)
    return (green - nir) / (green + nir + 1e-6)


# ------------------------------------------------------------
# 7. CREATE TILES
# ------------------------------------------------------------
def create_tiles(img, tile_size=128):
    h, w, c = img.shape
    tiles = view_as_blocks(img, block_shape=(tile_size, tile_size, c))
    tiles = tiles.reshape(-1, tile_size, tile_size, c)
    return tiles


# ------------------------------------------------------------
# 8. SHOW IMAGE
# ------------------------------------------------------------
def show_image(title, img, cmap=None):
    if img is None:
        return
    plt.imshow(img, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.show()


# ------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()
    image_path = args.image_path


    # Step 1: Auto convert to TIFF
    image_path = convert_to_tiff(image_path)

    # Step 2: Load image
    img, dataset = load_image(image_path)

    cleaned = clean_image(img)
    resized = resize_image(cleaned)
    normalized = normalize(resized)

    ndvi = compute_ndvi(resized)
    ndwi = compute_ndwi(resized)

    tiles = create_tiles(resized, tile_size=128)
    print("Total tiles created:", len(tiles))

    # Visual output
    show_image("Original (Resized)", resized)
    show_image("NDVI", ndvi, cmap="Greens")
    show_image("NDWI", ndwi, cmap="Blues")


