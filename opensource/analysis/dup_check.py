"""Find near-duplicate images across train/val/test (difference hash, 16x16, Hamming distance <= 12 of 256 bits)."""
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
R = Path("/home/cw0032/thesis/datasets/blade_defect_det/images")
fs = sorted(p for p in R.glob("*/*") if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
def dh(p):
    im = Image.open(p); im.draft("L", (256, 256)); a = np.asarray(im.convert("L").resize((17, 16)), float)
    return (a[:, 1:] > a[:, :-1]).ravel()
H = np.array([dh(p) for p in fs]); D = (H[:, None] != H[None]).sum(-1)
pairs = [(D[i, j], fs[i], fs[j]) for i in range(len(fs)) for j in range(i + 1, len(fs)) if D[i, j] <= 12]
for d, a, b in sorted(pairs, key=lambda x: x[0]):
    print(f"{d:3d}  {a.parent.name}/{a.name}  {b.parent.name}/{b.name}")
print(len(fs), "images,", len(pairs), "near-duplicate pairs;", sum(a.parent.name != b.parent.name for _, a, b in pairs), "across splits")
