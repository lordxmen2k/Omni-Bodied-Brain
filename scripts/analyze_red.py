from PIL import Image
import numpy as np
from pathlib import Path

img_path = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\verify_lift_fix\after_drop_in_bucket.png")
img = np.array(Image.open(img_path).convert("RGB"))
H, W = img.shape[:2]
print(f"image size: {W}x{H}")

R, G, B = img[..., 0], img[..., 1], img[..., 2]

for label, rmin, rminus_g, rminus_b in [
    ("strict", 200, 80, 80),
    ("medium", 180, 60, 60),
    ("relaxed", 150, 30, 30),
    ("any-red", 130, 20, 20),
]:
    m = (R > rmin) & (R - G > rminus_g) & (R - B > rminus_b)
    n = int(m.sum())
    if n > 0:
        ys, xs = np.where(m)
        print(f"  {label} (R>{rmin},R-G>{rminus_g},R-B>{rminus_b}): {n} px, centroid=({xs.mean():.0f},{ys.mean():.0f}), bbox=({xs.min()},{ys.min()})-({xs.max()},{ys.max()})")
    else:
        print(f"  {label}: 0 px")

red_intensity = R.astype(int) - np.maximum(G, B).astype(int)
i = np.unravel_index(np.argmax(red_intensity), red_intensity.shape)
print(f"most-red pixel: pos=({i[1]},{i[0]}) RGB={tuple(img[i[0], i[1]])} score={int(red_intensity[i])}")

m = (R > 120) & (R > G + 10) & (R > B + 10)
print(f"any reddish (R>120, R>G+10, R>B+10): {int(m.sum())} px")

# Show all unique colors near red
mask = (R.astype(int) - G.astype(int)) > 50
ys, xs = np.where(mask)
if len(xs) > 0:
    colors = img[ys, xs]
    unique = np.unique(colors, axis=0)
    print(f"\nunique colors where R-G>50: {len(unique)}")
    # Top 5 most-red unique colors
    intensity = unique[:, 0].astype(int) - unique[:, 1].astype(int) - unique[:, 2].astype(int)
    top = unique[np.argsort(-intensity)][:5]
    for c in top:
        print(f"  RGB={tuple(c)}")