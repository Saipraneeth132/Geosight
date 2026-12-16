# ============================================
# Planet AI - NDVI & NDWI Professional Generator
# ============================================

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------
# CONFIG
# --------------------------------------------
INPUT_IMAGE = "input/post.png"   # 🔁 change if needed
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================
# INDEX COMPUTATIONS
# ============================================

def compute_ndvi(rgb_image):
    """
    Approximate NDVI using RGB (since NIR not available)

    NDVI ≈ (G - R) / (G + R)
    """

    arr = np.array(rgb_image).astype(np.float32)

    R = arr[:, :, 0]
    G = arr[:, :, 1]

    eps = 1e-6
    ndvi = (G - R) / (G + R + eps)

    return np.clip(ndvi, -1, 1)


def compute_ndwi(rgb_image):
    """
    Approximate NDWI using visible bands

    NDWI ≈ (G - B) / (G + B)
    """

    arr = np.array(rgb_image).astype(np.float32)

    G = arr[:, :, 1]
    B = arr[:, :, 2]

    eps = 1e-6
    ndwi = (G - B) / (G + B + eps)

    return np.clip(ndwi, -1, 1)


# ============================================
# RENDER FUNCTION (PROFESSIONAL)
# ============================================

def render_index_map(index_map, title, save_path, cmap="RdYlGn"):
    """
    Render smooth, publication-quality map
    """

    # 🔥 Smooth to remove pixelation
    index_smooth = cv2.GaussianBlur(index_map, (7, 7), 0)

    plt.figure(figsize=(6, 6))

    im = plt.imshow(
        index_smooth,
        cmap=cmap,
        vmin=-1,
        vmax=1
    )

    # Professional colorbar
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label(title + " Value", fontsize=10)

    plt.title(title, fontsize=12, weight="bold")
    plt.axis("off")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[SUCCESS] Saved -> {save_path}")


# ============================================
# MAIN PIPELINE
# ============================================

def main():

    print("[INFO] Loading image...")
    img = Image.open(INPUT_IMAGE).convert("RGB")

    # Resize for consistency
    img = img.resize((512, 512))

    # ----------------------------
    # NDVI
    # ----------------------------
    print("[INFO] Computing NDVI...")
    ndvi = compute_ndvi(img)

    ndvi_path = os.path.join(OUTPUT_DIR, "ndvi_result.png")
    render_index_map(
        ndvi,
        title="NDVI Results",
        save_path=ndvi_path,
        cmap="RdYlGn"   # green vegetation style
    )

    # ----------------------------
    # NDWI
    # ----------------------------
    print("[INFO] Computing NDWI...")
    ndwi = compute_ndwi(img)

    ndwi_path = os.path.join(OUTPUT_DIR, "ndwi_result.png")
    render_index_map(
        ndwi,
        title="NDWI Results",
        save_path=ndwi_path,
        cmap="RdYlGn"   # keep same style as your NDVI figure
    )

    print("\n✅ ALL DONE — Ready for paper submission!")


# ============================================
# RUN
# ============================================

if __name__ == "__main__":
    main()
