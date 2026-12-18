"""Double blade_defect_det by transplanting transformed real defects onto normal blade images.

For every original image one synthetic image is made with the same number of defects of each class,
in the same split, so per split and per class the number of boxes and of images exactly doubles.
Defects are taken only from real (non-synthetic) defects of the same side of the split:
train images use train defects, val/test images use val+test defects. Normal backgrounds are split
the same way (no background shared between train and val/test, incl. the existing synthetic cracks).

  python build_aug_dataset.py bank        # extract defect templates + review sheets
  python build_aug_dataset.py generate    # synthesise images + labels + previews
Run in the det-yolo env (OpenCV). Output: /home/cw0032/thesis/datasets/blade_defect_det_aug
"""
import argparse, csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/cw0032/thesis/datasets")
SRC = ROOT / "blade_defect_det"
OUT = ROOT / "blade_defect_det_aug"
BANK = OUT / "_bank"
sys.path.insert(0, str(ROOT / "zipdata/self"))
from synth_crack import extract_one, imread  # noqa: E402
from synth_generate import blade_mask, render_crack, whitelist_files  # noqa: E402

CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
LM_LABEL = ["Leading Edge Erosion", "Coating Detachment", "crack"]  # original LabelMe names
SPLITS = ["train", "val", "test"]
POOL = {"train": "train", "val": "eval", "test": "eval"}  # defect / background pool per split
COLORS = [(0, 140, 255), (255, 80, 0), (0, 0, 255)]  # BGR per class for previews
SEED = 2026


def load_src(split):
    g = json.loads((SRC / f"annotations/instances_{split}.json").read_text())
    return g, {i["id"]: i for i in g["images"]}


def synth_files():
    return {r["file"]: r for r in csv.DictReader(open(SRC / "file_mapping.csv"))}


# ------------------------------------------------------------------ defect bank
def poly_mask(shape, poly, dil=0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    if dil > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
    return m


def extract_blob(img, poly):
    """Blob defect -> dict(ratio HxWx3 float32 (= image / defect-free background), alpha HxW) or None."""
    H, W = img.shape[:2]
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    size = max(x1 - x0, y1 - y0)
    pad = int(0.6 * size) + 10
    X0, Y0, X1, Y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad + 1)), int(min(H, y1 + pad + 1))
    crop = img[Y0:Y1, X0:X1]
    p = poly - [X0, Y0]
    inbox = poly_mask(crop.shape[:2], p, 1)
    # background without the defect: inpaint the (dilated) box on a downscaled copy
    f = min(1.0, 400 / max(crop.shape[:2]))
    cs = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else crop
    hole = poly_mask(cs.shape[:2], p * f, max(2, int(0.08 * size * f)))
    bg = cv2.inpaint(cs, hole, 5, cv2.INPAINT_TELEA)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.5)
    if f < 1:
        bg = cv2.resize(bg, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
    lab_c = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    dE = cv2.GaussianBlur(np.linalg.norm(lab_c - lab_b, axis=2), (0, 0), 0.8)
    v = np.clip(dE[inbox > 0] * 2, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu / 2, 9.0)
    m = ((dE > thr) & (inbox > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    amax = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.1 * amax]).astype(np.uint8)
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    keep = cv2.drawContours(np.zeros_like(keep), cnts, -1, 1, -1)  # fill holes
    frac = keep.sum() / max(inbox.sum(), 1)
    if keep.sum() < 12 or frac < 0.06:
        return None
    # reject defects whose surroundings mix blade and sky/ground (the ratio would carry that background)
    ring = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.25 * size) + 5,) * 2)) & (1 - keep)
    rv = lab_c[ring > 0]
    if len(rv) >= 20:
        _, lbl, cen = cv2.kmeans(rv.astype(np.float32), 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                 3, cv2.KMEANS_PP_CENTERS)
        share = np.bincount(lbl.ravel(), minlength=2) / len(lbl)
        if share.min() > 0.1 and np.linalg.norm(cen[0] - cen[1]) > 35:
            # two surfaces around the defect (blade edge): the background under the mask must be one surface only
            # -> keep only the part of the defect lying on the blade side (the surface most of the defect sits on)
            yy, xx = np.where(keep > 0)
            near = np.linalg.norm(lab_b[yy, xx][:, None] - cen[None], axis=2).argmin(1)
            host = int(near.mean() > 0.5)
            if (near == host).mean() < 0.6:
                return "mixed"
            keep[yy[near != host], xx[near != host]] = 0
            keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            if keep.sum() < 12:
                return "mixed"
    alpha = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), max(0.7, 0.012 * size))
    ratio = np.clip(crop.astype(np.float32) / np.maximum(bg.astype(np.float32), 1), 0.15, 4.0)
    ys, xs = np.where(alpha > 0.01)
    a1, b1, a2, b2 = max(0, ys.min() - 3), max(0, xs.min() - 3), ys.max() + 4, xs.max() + 4
    return dict(ratio=ratio[a1:a2, b1:b2], alpha=alpha[a1:a2, b1:b2], frac=float(frac),
                vis=(crop, keep, (X0, Y0)))


def build_bank():
    BANK.mkdir(parents=True, exist_ok=True)
    fm = synth_files()
    stats = Counter()
    for split in SPLITS:
        g, ims = load_src(split)
        for a in g["annotations"]:
            im = ims[a["image_id"]]
            if fm[im["file_name"]]["source_file"].startswith("synth"):
                continue
            c = a["category_id"]
            img = imread(SRC / "images" / split / im["file_name"])
            poly = np.array(a["segmentation"][0], np.float64).reshape(-1, 2)
            rect = cv2.minAreaRect(poly.astype(np.float32))
            s1024 = 1024 / max(im["width"], im["height"])
            meta = dict(cls=c, pool=POOL[split], src=f"{split}/{im['file_name']}#{a['id']}",
                        long1024=float(max(rect[1]) * s1024), short1024=float(min(rect[1]) * s1024),
                        src_max=max(im["width"], im["height"]))
            if c == 2:
                x, y, w, h = a["bbox"]
                t = extract_one(img, [int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h))])
                if t is None:
                    stats[f"fail_{c}_{POOL[split]}"] += 1; continue
                np.savez_compressed(BANK / f"c{c}_{split}_{a['id']:04d}.npz", dark=t["dark"], mask=t["mask"],
                                    meta=json.dumps(meta))
            else:
                t = extract_blob(img, poly)
                if t is None or t == "mixed":
                    stats[f"{'mixed' if t else 'fail'}_{c}_{POOL[split]}"] += 1; continue
                np.savez_compressed(BANK / f"c{c}_{split}_{a['id']:04d}.npz", ratio=t["ratio"].astype(np.float16),
                                    alpha=t["alpha"].astype(np.float16), meta=json.dumps(meta))
                crop, keep, _ = t["vis"]
                s = 140 / max(crop.shape[:2])
                tile = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ks = cv2.resize(keep, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(ks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                tile2 = cv2.drawContours(tile.copy(), cnts, -1, (0, 255, 0), 1)
                cv2.imwrite(str(BANK / f"_vis_c{c}_{split}_{a['id']:04d}.png"), np.hstack([tile, tile2]))
            stats[f"ok_{c}_{POOL[split]}"] += 1
    print(dict(sorted(stats.items())))
    bank_sheets()


def bank_sheets():
    for c in (0, 1):
        for pool in ("train", "eval"):
            fs = sorted(f for f in BANK.glob(f"_vis_c{c}_*.png") if POOL[f.stem.split("_")[3]] == pool)
            tiles = []
            for f in fs:
                t = cv2.imread(str(f)); h, w = t.shape[:2]
                cell = np.full((150, 290, 3), 255, np.uint8); cell[:min(h, 150), :min(w, 290)] = t[:150, :290]
                tiles.append(cell)
            while len(tiles) % 6: tiles.append(np.full((150, 290, 3), 255, np.uint8))
            rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
            cv2.imwrite(str(BANK / f"sheet_{CLASSES[c]}_{pool}.jpg"), np.vstack(rows))


def load_bank():
    bank = defaultdict(list)
    for f in sorted(BANK.glob("c*.npz")):
        z = np.load(f)
        t = json.loads(str(z["meta"])); t["name"] = f.stem
        if t["cls"] == 2:
            t.update(dark=z["dark"], mask=z["mask"])
        else:
            t.update(ratio=z["ratio"].astype(np.float32), alpha=z["alpha"].astype(np.float32))
        bank[(t["pool"], t["cls"])].append(t)
    return bank


# ------------------------------------------------------------------ transforms
def pca(mask):
    ys, xs = np.where(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]; pr = (pts - c) @ ax; pr2 = (pts - c) @ vt[1]
    return c, math.degrees(math.atan2(ax[1], ax[0])), pr.max() - pr.min() + 1, pr2.max() - pr2.min() + 1


def elastic(arrs, rng, amp, borders):
    size = arrs[0].shape[:2]
    g = 4
    fx = cv2.resize(rng.standard_normal((g, g)).astype(np.float32), size[::-1], interpolation=cv2.INTER_CUBIC) * amp
    fy = cv2.resize(rng.standard_normal((g, g)).astype(np.float32), size[::-1], interpolation=cv2.INTER_CUBIC) * amp
    gy, gx = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    return [cv2.remap(a, gx + fx, gy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=b)
            for a, b in zip(arrs, borders)]


def render_blob(t, rng, long_px, angle_deg):
    """Blob template -> (ratio, alpha, params): long side ~long_px, main axis at angle_deg, reshaped."""
    c, phi, Lt, Wt = pca(t["alpha"] > 0.5)
    sl, sw = rng.uniform(0.75, 1.35), rng.uniform(0.75, 1.35)
    s = long_px / Lt
    flip = rng.random() < 0.5
    R0 = cv2.getRotationMatrix2D((0, 0), phi, 1.0)[:, :2]
    th = math.radians(angle_deg)
    R1 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A = R1 @ np.diag([s * sl, s * sw * (-1 if flip else 1)]) @ R0
    hh, ww = t["alpha"].shape
    corners = (np.array([[0, 0], [ww, 0], [0, hh], [ww, hh]]) - c) @ A.T
    half = int(np.abs(corners).max() + 0.1 * long_px + 6)
    size = 2 * half + 1
    M = np.hstack([A, (np.array([half, half]) - A @ c)[:, None]])
    interp = cv2.INTER_AREA if s * max(sl, sw) < 1 else cv2.INTER_CUBIC
    ratio = cv2.warpAffine(t["ratio"], M, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    alpha = cv2.warpAffine(t["alpha"], M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    amp = rng.uniform(0.0, 0.06) * long_px
    if amp > 0.8:
        ratio, alpha = elastic([ratio, alpha], rng, amp, [(1, 1, 1), 0])
    morph = "none"
    if long_px > 20 and rng.random() < 0.3:
        k = np.ones((3, 3), np.uint8)
        if rng.random() < 0.5: alpha, morph = cv2.dilate(alpha, k), "dilate"
        else: alpha, morph = cv2.erode(alpha, k), "erode"
    gain = rng.uniform(0.75, 1.15)
    ratio = np.clip(1 + gain * (ratio - 1), 0.05, 1.5)  # cap brightening: avoids saturated white blobs
    return ratio, np.clip(alpha, 0, 1), dict(scale=round(float(s), 3), stretch_len=round(sl, 2), stretch_wid=round(sw, 2),
                                             flip=bool(flip), angle=round(angle_deg, 1), elastic=round(float(amp), 1),
                                             morph=morph, gain=round(gain, 2))


# ------------------------------------------------------------------ backgrounds
def norm_stem(name):
    return Path(name).stem.replace(" ", "_").replace("(", "").replace(")", "")


def split_bases(rng):
    wl = whitelist_files()
    by_stem = {norm_stem(f.name): f for f in wl}
    used = defaultdict(set)  # pool -> bases used by the existing synthetic cracks
    for r in csv.DictReader(open(SRC / "file_mapping.csv")):
        if r["source_file"].startswith("synth"):
            stem = norm_stem(r["source_file"].split("_", 2)[2])
            used[POOL[r["split"]]].add(by_stem[stem])
    assert not (used["train"] & used["eval"])
    free = [f for f in wl if f not in used["train"] and f not in used["eval"]]
    free = [free[i] for i in rng.permutation(len(free))]
    n_eval = max(0, 20 - len(used["eval"]))
    ev = sorted(used["eval"]) + free[:n_eval]
    tr = sorted(used["train"]) + free[n_eval:]
    return {"train": tr, "eval": ev}


def random_crop(img, rng):
    H, W = img.shape[:2]
    a = rng.uniform(0.5, 0.9)
    ar = rng.uniform(0.85, 1.15)
    w = int(min(W, W * math.sqrt(a) * ar)); h = int(min(H, H * a * W / w))
    x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
    out = img[y:y + h, x:x + w]
    flip = bool(rng.random() < 0.5)
    return (out[:, ::-1].copy() if flip else out.copy()), [x, y, w, h], flip


# ------------------------------------------------------------------ synthesis
def crop_mask(full_mask, sf, win, flip, shape):
    """Blade mask of the whole (reviewed) base image -> mask of the crop at the blade_mask working scale."""
    x, y, w, h = win
    sub = full_mask[int(y * sf):int(round((y + h) * sf)), int(x * sf):int(round((x + w) * sf))]
    if flip:
        sub = sub[:, ::-1]
    s = 1024 / max(shape)
    return cv2.resize(np.ascontiguousarray(sub), (int(shape[1] * s), int(shape[0] * s)), interpolation=cv2.INTER_NEAREST), s


def place_all(img, objs, bank, pool, rng, mask):
    """Try to place every class in objs on img (mask = (blade mask, scale)). Returns (out_img, annots) or None."""
    H, W = img.shape[:2]
    msm, s = mask
    if msm.sum() == 0:
        return None
    er = cv2.erode(msm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    inner = cv2.erode(msm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    dt = cv2.distanceTransform((msm > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.where(er > 0)
    if len(xs) < 1500:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    axis_deg = math.degrees(math.atan2(vt[0][1], vt[0][0]))
    blade_w = 2 * float(dt.max()) / s
    gx, gy = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=5)
    near_edge = np.where((er > 0) & (dt <= max(0.2 * dt.max(), 12)))
    out = img.astype(np.float32)
    occ = np.zeros(msm.shape, np.uint8)
    maxside = max(H, W)
    annots = []
    for c in sorted(objs, key=lambda k: {0: 1, 1: 0, 2: 2}[k]):
        tpls = bank[(pool, c)]
        done = False
        for tries in range(80):
            t = tpls[int(rng.integers(len(tpls)))]
            shrink = 0.97 ** tries
            if c == 0 and len(near_edge[0]):
                j = int(rng.integers(len(near_edge[0]))); py, px = near_edge[0][j], near_edge[1][j]
                tang = math.degrees(math.atan2(gx[py, px], -gy[py, px]))  # tangent = gradient rotated 90 deg
                ang = tang + rng.uniform(-20, 20)
            else:
                j = int(rng.integers(len(xs))); py, px = ys[j], xs[j]
                if c == 2:
                    ang = axis_deg + 90 + rng.uniform(-30, 30) if rng.random() < 0.75 else axis_deg + rng.uniform(-15, 15)
                else:
                    ang = rng.uniform(0, 360)
            L = t["long1024"] * maxside / 1024 * rng.uniform(0.8, 1.25) * shrink
            if c == 2:
                L = float(np.clip(L, max(0.02 * maxside, 24), 0.8 * blade_w))
                w = float(np.clip(rng.uniform(0.0007, 0.0018) * maxside, 1.2, 12)); w = min(w, L / 15)
                patch, prm = render_crack(t, rng, L, w, ang)
                ratio, alpha = (1 - patch)[..., None].repeat(3, 2), np.ones_like(patch)
                foot = patch > 0.06 * patch.max()
            else:
                L = float(min(max(L, 8), 0.9 * blade_w))
                if L / pca(t["alpha"] > 0.5)[2] > 2.5 and tries < 60:
                    continue  # template would be upscaled >2.5x -> visibly blurrier than the background
                ratio, alpha, prm = render_blob(t, rng, L, ang)
                foot = alpha > 0.3
            hs = alpha.shape[0] // 2
            cx, cy = int(px / s), int(py / s)
            x0, y0 = cx - hs, cy - hs
            if x0 < 0 or y0 < 0 or x0 + alpha.shape[1] > W or y0 + alpha.shape[0] > H or foot.sum() < 6:
                continue
            fy_, fx_ = np.where(alpha > 0.05) if c != 2 else np.where(foot)
            sx_ = np.clip(((fx_ + x0) * s).astype(int), 0, msm.shape[1] - 1)
            sy_ = np.clip(((fy_ + y0) * s).astype(int), 0, msm.shape[0] - 1)
            region = inner if c == 0 else er
            if (region[sy_, sx_] == 0).any() or (occ[sy_, sx_] > 0).any():
                continue
            done = True
            break
        if not done:
            return None
        reg = out[y0:y0 + alpha.shape[0], x0:x0 + alpha.shape[1]]
        g = cv2.cvtColor(np.clip(reg, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        noise_sd = float(np.std(g - cv2.GaussianBlur(g, (0, 0), 2)))
        a = alpha[..., None]
        mix = 1 + a * (ratio - 1)
        if c == 2:
            mix = ratio  # crack: out = bg * (1 - dark), as in synth_generate
        wgt = np.clip(np.abs(mix - 1).max(2, keepdims=True) * 4, 0, 1)
        grain = rng.standard_normal(alpha.shape).astype(np.float32)[..., None] * noise_sd * wgt
        out[y0:y0 + alpha.shape[0], x0:x0 + alpha.shape[1]] = reg * mix + grain
        yy, xx = np.where(foot)
        rect = cv2.minAreaRect(np.stack([xx + x0, yy + y0], 1).astype(np.float32))
        rw, rh = rect[1]
        rect = (rect[0], (max(rw, 4) + 4, max(rh, 4) + 4) if c == 2 else (rw * 1.06 + 3, rh * 1.06 + 3), rect[2])
        box = cv2.boxPoints(rect)
        box[:, 0] = np.clip(box[:, 0], 0, W - 1); box[:, 1] = np.clip(box[:, 1], 0, H - 1)
        d = cv2.dilate(foot.astype(np.uint8), np.ones((15, 15), np.uint8))
        yy, xx = np.where(d > 0)
        occ[np.clip(((yy + y0) * s).astype(int), 0, occ.shape[0] - 1), np.clip(((xx + x0) * s).astype(int), 0, occ.shape[1] - 1)] = 1
        annots.append(dict(cls=c, poly=box.astype(float), template=t["src"], length=round(L, 1), cx=cx, cy=cy, **prm))
    return np.clip(out, 0, 255).astype(np.uint8), annots


def generate():
    rng = np.random.default_rng(SEED)
    bank = load_bank()
    print({k: len(v) for k, v in sorted(bank.items())})
    bases = split_bases(rng)
    print("bases:", {k: len(v) for k, v in bases.items()})
    for d in ("images", "labels", "labels_obb", "labelme"):
        for sp in SPLITS:
            (OUT / d / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "annotations").mkdir(exist_ok=True)
    order = {p: [b[i] for i in rng.permutation(len(b))] for p, b in bases.items()}
    cursor = Counter()
    mcache = {}
    rows = []
    for sp in SPLITS:
        g, ims = load_src(sp)
        comp = defaultdict(list)
        for a in g["annotations"]:
            comp[a["image_id"]].append(a["category_id"])
        coco = dict(images=[], annotations=[], categories=g["categories"])
        pool = POOL[sp]
        for im in g["images"]:
            objs = comp[im["id"]]
            res = None
            for attempt in range(30):
                bp = order[pool][cursor[pool] % len(order[pool])]; cursor[pool] += 1
                if bp not in mcache:
                    base = imread(bp); mcache.clear(); mcache[bp] = (base, *blade_mask(base))
                base, fm_, sf = mcache[bp]
                crop, win, flip = random_crop(base, rng)
                res = place_all(crop, objs, bank, pool, rng, crop_mask(fm_, sf, win, flip, crop.shape[:2]))
                if res is not None:
                    break
            assert res is not None, im["file_name"]
            img, annots = res
            H, W = img.shape[:2]
            name = f"aug_{Path(im['file_name']).stem}"
            cv2.imwrite(str(OUT / "images" / sp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            iid = len(coco["images"])
            coco["images"].append(dict(id=iid, file_name=f"{name}.jpg", width=W, height=H))
            yolo, obb, shapes = [], [], []
            for k in annots:
                c, p = k["cls"], k["poly"]
                x0, y0 = p.min(0); x1, y1 = p.max(0)
                yolo.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                obb.append(f"{c} " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in p))
                coco["annotations"].append(dict(id=len(coco["annotations"]), image_id=iid, category_id=c, iscrowd=0,
                                                bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                                                area=round(float((x1 - x0) * (y1 - y0)), 2),
                                                segmentation=[[round(float(v), 2) for v in p.ravel()]]))
                shapes.append(dict(label=LM_LABEL[c], points=p.tolist(), group_id=None, description=f"synthetic from {k['template']}",
                                   shape_type="oriented_rectangle", flags={}, mask=None))
                rows.append(dict(file=f"{name}.jpg", split=sp, composition_of=im["file_name"], base=bp.name, crop_xywh=win, hflip=flip,
                                 cls=CLASSES[c], **{kk: vv for kk, vv in k.items() if kk not in ("cls", "poly")}))
            (OUT / "labels" / sp / f"{name}.txt").write_text("\n".join(yolo) + "\n")
            (OUT / "labels_obb" / sp / f"{name}.txt").write_text("\n".join(obb) + "\n")
            json.dump(dict(version="6.2.0", flags={}, shapes=shapes, imagePath=f"../../images/{sp}/{name}.jpg", imageData=None,
                           imageHeight=H, imageWidth=W), open(OUT / "labelme" / sp / f"{name}.json", "w"), ensure_ascii=False, indent=1)
            print(sp, name, [CLASSES[c][:4] for c in objs], bp.name, flush=True)
        (OUT / "annotations" / f"instances_{sp}.json").write_text(json.dumps(coco, ensure_ascii=False))
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(OUT / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    json.dump({p: [b.name for b in v] for p, v in bases.items()}, open(OUT / "bases.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bank", "generate"])
    a = ap.parse_args()
    build_bank() if a.cmd == "bank" else generate()
