import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# <-- Set path to your uploaded image (use the same file you used before)
image_path = r"C:\Users\Saipraneeth\OneDrive\Desktop\major\water_body_100_4band_autonir.tif"

# load RGB
bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
if bgr is None:
    raise FileNotFoundError(f"Cannot read {image_path}")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

# Build fake NIR (try two heuristics)
R = rgb[...,0]; G = rgb[...,1]; B = rgb[...,2]
fake_nir1 = 0.3*R + 0.6*G + 0.1*B       # original heuristic
fake_nir2 = 0.05*R + 0.7*G + 0.25*B     # alternative (gives lower NIR over water)

# compute NDWI = (G - NIR)/(G + NIR)
def ndwi_from(nir):
    denom = (G + nir)
    with np.errstate(divide='ignore', invalid='ignore'):
        nd = (G - nir) / (denom + 1e-8)
    return nd

ndwi1 = ndwi_from(fake_nir1)
ndwi2 = ndwi_from(fake_nir2)

# print stats
def stats(name, arr):
    print(f"{name}: min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}, mean={np.nan3f if np.isnan(arr).all() else np.nanmean(arr):.3f}")

print("NDWI stats (heuristic1):", np.nanmin(ndwi1), np.nanmax(ndwi1), np.nanmean(ndwi1))
print("NDWI stats (heuristic2):", np.nanmin(ndwi2), np.nanmax(ndwi2), np.nanmean(ndwi2))

# compute percents for several thresholds
h, w = ndwi1.shape
for th in [0.4, 0.2, 0.0, -0.1, -0.2]:
    pct1 = np.sum(ndwi1 > th) / (h*w) * 100.0
    pct2 = np.sum(ndwi2 > th) / (h*w) * 100.0
    print(f"Threshold {th:5.2f} -> pct1: {pct1:.2f}% | pct2: {pct2:.2f}%")

# Fallback: HSV-based blue detection (works for visible water)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
# tune these ranges if needed
lower_blue = np.array([90, 30, 30])   # H,S,V
upper_blue = np.array([160, 255, 255])
blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
blue_pct = np.sum(blue_mask > 0) / (h*w) * 100.0
print(f"HSV blue mask percent: {blue_pct:.2f}%")

# visualize results side-by-side for pick (matplotlib)
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1,4, figsize=(18,6))
axs[0].imshow(rgb.astype(np.uint8)); axs[0].set_title("Original")
im1=axs[1].imshow(ndwi1, cmap='Blues', vmin=-1, vmax=1); axs[1].set_title("NDWI heuristic1"); fig.colorbar(im1, ax=axs[1])
im2=axs[2].imshow(ndwi2, cmap='Blues', vmin=-1, vmax=1); axs[2].set_title("NDWI heuristic2"); fig.colorbar(im2, ax=axs[2])
axs[3].imshow(blue_mask, cmap='gray'); axs[3].set_title(f"HSV blue mask {blue_pct:.2f}%")
for a in axs: a.axis('off')
plt.show()

