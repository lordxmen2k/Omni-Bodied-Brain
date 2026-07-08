"""Quick check: where is the red ball in each captured pickup frame?"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\pickup_from_bucket")

for name in sorted(OUT.glob("*.png")):
    img = np.array(Image.open(name).convert("RGB"))
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    m = (R > 120) & (R - G > 30) & (R - B > 30)
    n = int(m.sum())
    if n > 0:
        ys, xs = np.where(m)
        intensity = R[ys, xs].astype(int) - G[ys, xs].astype(int) - B[ys, xs].astype(int)
        idx = np.argmax(intensity)
        most_red = (int(xs[idx]), int(ys[idx]))
        print(f"{name.name}: {n} px, peak={most_red}, RGB={tuple(img[ys[idx], xs[idx]].tolist())}")
    else:
        print(f"{name.name}: 0 px (no red ball visible)")