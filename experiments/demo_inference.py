# demo_inference.py
# Lightweight fallback: produce polygons JSON + mask from pre/post images (no trained weights)

import os
import json
from PIL import Image
import numpy as np
from imantics import Mask, Polygons
from uuid import uuid4
from shapely.geometry import mapping
from skimage import measure
from simplification.cutil import simplify_coords_vwp

INPUT_PRE = "input/pre.png"
INPUT_POST = "input/post.png"
OUT_JSON = "results/demo_preds.json"
OUT_MASK = "results/demo_mask.png"

os.makedirs("results", exist_ok=True)

def make_diff_mask(pre_path, post_path, size=(512,512), thresh=0.08):
    pre = Image.open(pre_path).convert("RGB").resize(size)
    post = Image.open(post_path).convert("RGB").resize(size)
    a = np.array(pre).astype(np.float32)/255.0
    b = np.array(post).astype(np.float32)/255.0
    diff = np.mean(np.abs(a - b), axis=2)
    mask = (diff > thresh).astype(np.uint8)  # 0/1
    return mask

def polygons_from_mask(mask):
    # find connected components and create polygons
    polys = []
    contours = measure.find_contours(mask, 0.5)
    for contour in contours:
        # contour is (N,2) in (row, col) coords -> convert to (x,y)
        coords = [(float(c[1]), float(c[0])) for c in contour]
        if len(coords) >= 3:
            # simplify with vwp
            try:
                simplified = simplify_coords_vwp(np.array(coords), 0.5)
                if len(simplified) >= 3:
                    poly = [(float(p[0]), float(p[1])) for p in simplified]
                    # ensure closed
                    if poly[0] != poly[-1]:
                        poly.append(poly[0])
                    polys.append(poly)
            except Exception:
                pass
    return polys

def create_wkt(poly):
    s = "POLYGON (("
    s += ",".join(f"{x} {y}" for x,y in poly)
    s += "))"
    return s

def create_json(polys):
    out = {"features":{"lng_lat":[], "xy": []}, "metadata":{}}
    for poly in polys:
        if len(poly) >= 4:
            wkt = create_wkt(poly)
            uid = str(uuid4())
            out['features']['xy'].append({'properties':{'feature_type':'building','uid':uid}, 'wkt': wkt})
    return out

def compute_damage_percent(mask):
    return 100.0 * (mask>0).sum() / mask.size

if __name__ == "__main__":
    if not os.path.exists(INPUT_PRE) or not os.path.exists(INPUT_POST):
        raise SystemExit("Place pre.png and post.png into the input/ folder.")
    mask = make_diff_mask(INPUT_PRE, INPUT_POST, size=(512,512), thresh=0.08)
    Image.fromarray((mask*255).astype('uint8')).save(OUT_MASK)
    polys = polygons_from_mask(mask)
    j = create_json(polys)
    with open(OUT_JSON, "w") as f:
        json.dump(j, f, indent=2)
    pct = compute_damage_percent(mask)
    print(f"[demo] Saved mask -> {OUT_MASK}")
    print(f"[demo] Saved json -> {OUT_JSON}")
    print(f"[demo] Damage percent (pixel-based): {pct:.3f}%")
