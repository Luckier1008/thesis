"""Double the coating_detachment class of blade_defect_det with AI-blended synthetic defects.

Typical real coating-detachment defects are reshaped (length / width / shape / angle), placed on reviewed
normal blade images and then re-drawn by SDXL inpainting so that edges, texture and lighting blend into the
new surface. For every original image that contains coating_detachment, one synthetic image with the same
number of coating_detachment boxes (and nothing else) is made in the same split, so per split the number of
class-1 boxes and of class-1 images exactly doubles. Defects and backgrounds never cross splits.

  python build_cd_aigen.py select                 # extract candidates -> selection/sheet_*.jpg
  (edit selection/selected.json)
  python build_cd_aigen.py generate [--limit N]   # synthesise (needs GPU)
Run with /home/cw0032/thesis/.venv-inpaint/bin/python.  Output: datasets/blade_defect_det_cd_aigen
"""
import argparse, csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/cw0032/thesis/datasets")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zipdata/self"))
from build_aug_dataset import (SRC, load_src, synth_files, extract_blob, pca, elastic, split_bases,  # noqa: E402
                               random_crop, crop_mask, norm_stem)
from synth_crack import imread  # noqa: E402
from synth_generate import blade_mask  # noqa: E402

OUT = ROOT / "blade_defect_det_cd_aigen"
SEL = OUT / "selection"
MODELS = Path("/home/cw0032/thesis/models")
CLS = 1
PREFIX = "cdgen"  # synthetic file name prefix
LM_NAME = "Coating Detachment"  # LabelMe label
WIDTH_RANGE = (0.5, 1.6)  # width scale relative to length scale
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
SPLITS = ["train", "val", "test"]
SEED = 2027
BAND = True  # re-draw only the boundary band
THIN = False  # thin defects (cracks, streaks): band, core and shape check scale with defect thickness, not length
LOWFREQ = False  # take low frequencies from the coarse composite (colour lock)
PROMPT = ("close-up drone inspection photo of a white wind turbine blade surface with coating detachment, "
          "peeled paint flakes exposing the underlying layer, irregular jagged chipped edges, rough texture, realistic, "
          "high detail, sharp focus")
NEG = ("text, watermark, cartoon, painting, rust, metal, hole, blood, plant, insect, blurry, smooth, clean, "
       "oversaturated, frame, border")


# ------------------------------------------------------------------ 1. candidate selection
def select():
    SEL.mkdir(parents=True, exist_ok=True)
    fm = synth_files()
    stats = Counter()
    for split in SPLITS:
        g, ims = load_src(split)
        tiles = []
        for a in g["annotations"]:
            if a["category_id"] != CLS:
                continue
            im = ims[a["image_id"]]
            if fm[im["file_name"]]["source_file"].startswith("synth"):
                continue
            img = imread(SRC / "images" / split / im["file_name"])
            poly = np.array(a["segmentation"][0], np.float64).reshape(-1, 2)
            t = extract_blob(img, poly)
            if t is None or t == "mixed":
                stats[f"{split}_{'mixed' if t else 'fail'}"] += 1
                continue
            rect = cv2.minAreaRect(poly.astype(np.float32))
            meta = dict(split=split, src=f"{split}/{im['file_name']}#{a['id']}", ann=a["id"],
                        long_rel=float(max(rect[1]) / max(im["width"], im["height"])),
                        short_rel=float(min(rect[1]) / max(im["width"], im["height"])), frac=t["frac"])
            name = f"{split}_{a['id']:04d}"
            np.savez_compressed(SEL / f"{name}.npz", ratio=t["ratio"].astype(np.float16),
                                alpha=t["alpha"].astype(np.float16), meta=json.dumps(meta))
            crop, keep, _ = t["vis"]
            s = 180 / max(crop.shape[:2])
            tile = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ks = cv2.resize(keep, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(ks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            pair = np.hstack([tile, cv2.drawContours(tile.copy(), cnts, -1, (0, 255, 0), 1)])
            cell = np.full((210, 370, 3), 255, np.uint8)
            cell[24:24 + min(pair.shape[0], 186), :min(pair.shape[1], 370)] = pair[:186, :370]
            cv2.putText(cell, f"{name}  L={meta['long_rel']:.3f}", (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            tiles.append(cell)
            stats[f"{split}_ok"] += 1
        while len(tiles) % 5:
            tiles.append(np.full((210, 370, 3), 255, np.uint8))
        rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
        for k in range(0, len(rows), 6):  # sheets of at most 30 tiles
            cv2.imwrite(str(SEL / f"sheet_{split}_{k // 6}.jpg"), np.vstack(rows[k:k + 6]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(dict(sorted(stats.items())))


# ------------------------------------------------------------------ 2. shape transforms
def load_selected():
    sel = json.loads((SEL / "selected.json").read_text())
    bank = {}
    for sp, names in sel.items():
        bank[sp] = []
        for n in names:
            z = np.load(SEL / f"{n}.npz")
            t = json.loads(str(z["meta"])); t["name"] = n
            t.update(ratio=z["ratio"].astype(np.float32), alpha=z["alpha"].astype(np.float32))
            core = t["alpha"] > 0.5
            if core.sum() < 5:  # faint thin defects: threshold relative to their own peak
                core = t["alpha"] > 0.5 * t["alpha"].max()
            t["core"] = core
            t["pca"] = pca(core)
            bank[sp].append(t)
    return bank


def render_cd(t, rng, long_px, angle_deg):
    """Template -> (ratio, alpha, params): main axis ~long_px at angle_deg, width / shape changed independently."""
    c, phi, Lt, Wt = t["pca"]
    sl = 1.0  # length is set by long_px (already randomised)
    sw = rng.uniform(*WIDTH_RANGE)  # width independent of length
    sh = rng.uniform(-0.25, 0.25)  # shear along the main axis
    s = long_px / Lt
    flip = rng.random() < 0.5
    R0 = cv2.getRotationMatrix2D((0, 0), phi, 1.0)[:, :2]  # main axis -> x
    th = math.radians(angle_deg)
    R1 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A = R1 @ np.array([[1, sh], [0, 1]]) @ np.diag([s * sl, s * sw * (-1 if flip else 1)]) @ R0
    hh, ww = t["alpha"].shape
    corners = (np.array([[0, 0], [ww, 0], [0, hh], [ww, hh]]) - c) @ A.T
    half = int(np.abs(corners).max() + 0.1 * long_px + 6)
    size = 2 * half + 1
    M = np.hstack([A, (np.array([half, half]) - A @ c)[:, None]])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    ratio = cv2.warpAffine(t["ratio"], M, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    alpha = cv2.warpAffine(t["alpha"], M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    amp = rng.uniform(0.0, 0.08) * long_px
    if amp > 0.8:
        ratio, alpha = elastic([ratio, alpha], rng, amp, [(1, 1, 1), 0])
    morph = "none"
    if long_px > 20 and rng.random() < 0.3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if rng.random() < 0.5: alpha, morph = cv2.dilate(alpha, k), "dilate"
        else: alpha, morph = cv2.erode(alpha, k), "erode"
    gain = rng.uniform(0.8, 1.15)
    ratio = np.clip(1 + gain * (ratio - 1), 0.05, 1.5)
    return ratio, np.clip(alpha, 0, 1), dict(scale=round(float(s), 3), width_scale=round(sw, 2), shear=round(sh, 2),
                                             flip=bool(flip), angle=round(angle_deg % 360, 1), elastic=round(float(amp), 1),
                                             morph=morph, gain=round(gain, 2))


# ------------------------------------------------------------------ 3. AI blending
class SDXL:
    def __init__(self):
        import torch
        from diffusers import AutoPipelineForInpainting, AutoencoderKL
        vae = AutoencoderKL.from_pretrained(MODELS / "sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        self.p = AutoPipelineForInpainting.from_pretrained(MODELS / "sdxl-inpaint", vae=vae, torch_dtype=torch.float16,
                                                           variant="fp16").to("cuda")
        self.p.set_progress_bar_config(disable=True)
        self.torch = torch

    def __call__(self, img_bgr, mask, strength, seed, steps=30):  # 1024x1024
        from PIL import Image
        g = self.torch.Generator("cuda").manual_seed(int(seed))
        out = self.p(prompt=PROMPT, negative_prompt=NEG, image=Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)),
                     mask_image=Image.fromarray(mask), strength=strength, guidance_scale=6.0, num_inference_steps=steps,
                     generator=g, width=1024, height=1024).images[0]
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)


def noise_level(img_f, sel):
    hf = img_f - cv2.GaussianBlur(img_f, (0, 0), 1.2)
    if sel.sum() < 30:
        return 0.0
    return float(np.median(np.abs(hf[sel])) * 1.4826)


def defect_region(dE, zone, foot):
    """Pixels that clearly differ from the defect-free surface (near the planted defect)."""
    v = np.clip(dE[zone] * 3, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu / 3 * 0.8, 6.0)
    m = ((cv2.GaussianBlur(dE, (0, 0), 0.8) > thr) & zone).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return np.zeros_like(foot)
    amax = st[1:, cv2.CC_STAT_AREA].max()
    return np.isin(lb, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.1 * amax]).astype(np.uint8)


def blend_defect(sd, base, ratio, alpha, cx, cy, rng, strength, n_cand, min_ctx=384, keep=0.5):
    """Coarse-composite the defect at (cx, cy) on base, then let SDXL re-draw it in context.
    Returns (new base, footprint mask in base coords, info) or None."""
    H, W = base.shape[:2]
    h, w = alpha.shape
    ys, xs = np.where(alpha > 0.1)
    if len(xs) < 5:
        return None  # faint render: nothing to blend
    L = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    side = int(np.clip(3.2 * L, min(min_ctx, H, W), min(H, W)))
    sx = int(np.clip(cx - side // 2, 0, W - side)); sy = int(np.clip(cy - side // 2, 0, H - side))
    crop = base[sy:sy + side, sx:sx + side].astype(np.float32)
    # defect patch in crop coordinates
    A = np.zeros((side, side), np.float32); R = np.ones((side, side, 3), np.float32)
    ox, oy = cx - w // 2 - sx, cy - h // 2 - sy
    a0x, a0y, a1x, a1y = max(0, -ox), max(0, -oy), min(w, side - ox), min(h, side - oy)
    if a1x <= a0x or a1y <= a0y:
        return None
    A[oy + a0y:oy + a1y, ox + a0x:ox + a1x] = alpha[a0y:a1y, a0x:a1x]
    R[oy + a0y:oy + a1y, ox + a0x:ox + a1x] = ratio[a0y:a1y, a0x:a1x]
    coarse = crop * (1 + A[..., None] * (R - 1))
    # repaint mask: defect grown by a margin so its edges and the surrounding surface are re-drawn too
    f = 1024 / side
    foot = (A > 0.1).astype(np.uint8)
    thick = 2 * float(cv2.distanceTransform(foot, cv2.DIST_L2, 3).max())  # defect thickness (px)
    grow = int(max(3, min(0.07 * L, 1.5 * thick) if THIN else 0.07 * L)) * 2 + 1
    rm = cv2.dilate(foot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    rm_soft = cv2.GaussianBlur(rm.astype(np.float32), (0, 0), max(1.0, grow / 4))
    er_k = max(1, int(0.2 * thick if THIN else 0.05 * L)) * 2 + 1
    core = cv2.GaussianBlur(cv2.erode(foot, np.ones((er_k, er_k), np.uint8)).astype(np.float32), (0, 0), max(1.0, er_k / 3))
    # BAND: SDXL sees the real defect interior and re-draws only the boundary band (edges + transition)
    sdmask = rm_soft * (1 - core) if BAND else rm_soft
    m1024 = (np.clip(cv2.resize(sdmask, (1024, 1024)) * 1.3, 0, 1) * 255).astype(np.uint8)
    c1024 = cv2.resize(np.clip(coarse, 0, 255).astype(np.uint8), (1024, 1024),
                       interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    base_lab = lab(crop)
    ring = (cv2.dilate(rm, np.ones((9, 9), np.uint8)) > 0) & (rm == 0)
    target_noise = noise_level(crop, ring)
    zone = cv2.dilate(foot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))) > 0
    best = None
    for k in range(n_cand):
        seed = int(rng.integers(1 << 30))
        gen = cv2.resize(sd(c1024, m1024, strength, seed), (side, side),
                         interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC).astype(np.float32)
        if LOWFREQ:  # colour lock: low frequencies from the coarse composite, details from SDXL
            sig = max(side / 96, 1.5)
            gen = gen + cv2.GaussianBlur(coarse, (0, 0), sig) - cv2.GaussianBlur(gen, (0, 0), sig)
        # defect core keeps the real texture; SDXL provides edges and the transition to the surface
        kp = 1.0 if BAND else keep
        gen = gen * (1 - kp * core[..., None]) + coarse * kp * core[..., None]
        # sensor grain matched to the surrounding surface
        cur = noise_level(gen, rm > 0)
        add = math.sqrt(max(target_noise ** 2 - cur ** 2, 0))
        if add > 0.3:
            gen = gen + rng.standard_normal((side, side, 1)).astype(np.float32) * add
        out = rm_soft[..., None] * gen + (1 - rm_soft[..., None]) * crop
        dE = np.linalg.norm(lab(out) - base_lab, axis=2)
        inside = dE[foot > 0]
        vis = float(np.percentile(inside, 75)) if len(inside) else 0.0
        m = defect_region(dE, zone, foot)
        if THIN:  # a 1-2 px shift of a thin line is not a shape change: compare with a tolerance
            kt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(0.5 * thick)) + 1,) * 2)
            mm, ff = cv2.dilate(m, kt), cv2.dilate(foot, kt)
        else:
            mm, ff = m, foot
        iou = float((mm & ff).sum() / max((mm | ff).sum(), 1))  # shape kept? (rejects invented shapes)
        score = vis / 10 + 3 * iou
        if best is None or score > best[0]:
            best = (score, out, m, seed, vis, iou)
    score, out, m, seed, vis, iou = best
    if vis < 7 or iou < 0.55:
        return None
    newb = base.copy()
    newb[sy:sy + side, sx:sx + side] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    full = np.zeros((H, W), np.uint8); full[sy:sy + side, sx:sx + side] = m
    repaint = np.zeros((H, W), np.uint8); repaint[sy:sy + side, sx:sx + side] = rm
    return newb, full, repaint, dict(seed=seed, vis=round(vis, 1), iou=round(iou, 2), ctx=side), \
        dict(coarse=np.clip(coarse, 0, 255).astype(np.uint8), out=newb[sy:sy + side, sx:sx + side].copy(),
             crop=crop.astype(np.uint8))


# ------------------------------------------------------------------ backgrounds per split
def split_bases3(rng):
    b = split_bases(rng)
    used = defaultdict(set)
    for r in csv.DictReader(open(SRC / "file_mapping.csv")):
        if r["source_file"].startswith("synth") and r["split"] in ("val", "test"):
            used[r["split"]].add(norm_stem(r["source_file"].split("_", 2)[2]))
    val, test, free = [], [], []
    for f in b["eval"]:
        st = norm_stem(f.name)
        (val if st in used["val"] else test if st in used["test"] else free).append(f)
    for f in free:
        (val if len(val) <= len(test) else test).append(f)
    return {"train": b["train"], "val": val, "test": test}


def place(sd, img, n, tpls, rng, mask, strength, n_cand, keep):
    H, W = img.shape[:2]
    msm, s = mask
    er = cv2.erode(msm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    dt = cv2.distanceTransform((msm > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.where(er > 0)
    if len(xs) < 1500:
        return None
    blade_w = 2 * float(dt.max()) / s
    maxside = max(H, W)
    occ = np.zeros((H, W), np.uint8)
    out = img.copy()
    annots, vis = [], []
    for _ in range(n):
        done = False
        for tries in range(60):
            t = tpls[int(rng.integers(len(tpls)))]
            L = t["long_rel"] * maxside * rng.uniform(0.6, 1.5) * 0.97 ** tries
            L = float(min(max(L, 14), 0.6 * blade_w))
            if L / t["pca"][2] > 3.0 and tries < 40:
                continue  # template would be upscaled >3x -> blurry
            ratio, alpha, prm = render_cd(t, rng, L, rng.uniform(0, 360))
            j = int(rng.integers(len(xs))); cx, cy = int(xs[j] / s), int(ys[j] / s)
            h, w = alpha.shape
            fy, fx = np.where(alpha > 0.05)
            gx, gy = fx + cx - w // 2, fy + cy - h // 2
            if gx.min() < 0 or gy.min() < 0 or gx.max() >= W or gy.max() >= H:
                continue
            sy_ = np.clip((gy * s).astype(int), 0, er.shape[0] - 1); sx_ = np.clip((gx * s).astype(int), 0, er.shape[1] - 1)
            if (er[sy_, sx_] == 0).any() or (occ[gy, gx] > 0).any():
                continue
            res = blend_defect(sd, out, ratio, alpha, cx, cy, rng, strength, n_cand, keep=keep)
            if res is None:
                continue
            out, foot, repaint, info, v = res
            done = True
            break
        if not done:
            return None
        yy, xx = np.where(foot > 0)
        rect = cv2.minAreaRect(np.stack([xx, yy], 1).astype(np.float32))
        rect = (rect[0], (rect[1][0] * 1.06 + 3, rect[1][1] * 1.06 + 3), rect[2])
        box = cv2.boxPoints(rect)
        box[:, 0] = np.clip(box[:, 0], 0, W - 1); box[:, 1] = np.clip(box[:, 1], 0, H - 1)
        occ |= cv2.dilate(repaint, np.ones((15, 15), np.uint8))
        annots.append(dict(poly=box.astype(float), template=t["src"], length=round(L, 1), cx=cx, cy=cy, **prm, **info))
        vis.append(v)
    return out, annots, vis


def generate(limit=0, strength=0.5, n_cand=3, keep=0.0, only=None, reseed=0):
    """only: set of output names (e.g. {"crackgen_slender_0065"}) to re-generate in place; everything else is kept."""
    rng = np.random.default_rng(SEED)
    bank = load_selected()
    print({k: len(v) for k, v in bank.items()})
    bases = split_bases3(rng)  # always from SEED: the background split must not change on a re-run
    print("bases:", {k: len(v) for k, v in bases.items()})
    if reseed:
        rng = np.random.default_rng(SEED + reseed)
    for d in ("images", "labels", "labels_obb", "labelme"):
        for sp in SPLITS:
            (OUT / d / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "annotations").mkdir(exist_ok=True); (OUT / "preview" / "pairs").mkdir(parents=True, exist_ok=True)
    sd = SDXL()
    order = {p: [b[i] for i in rng.permutation(len(b))] for p, b in bases.items()}
    cursor = Counter()
    mcache = {}
    rows = []
    made = 0
    for sp in SPLITS:
        g, ims = load_src(sp)
        cnt = Counter(a["image_id"] for a in g["annotations"] if a["category_id"] == CLS)
        coco = dict(images=[], annotations=[], categories=g["categories"])
        if only:  # keep everything that is not re-generated
            old = json.loads((OUT / "annotations" / f"instances_{sp}.json").read_text())
            drop = {i["id"] for i in old["images"] if Path(i["file_name"]).stem in only}
            coco["images"] = [i for i in old["images"] if i["id"] not in drop]
            coco["annotations"] = [a for a in old["annotations"] if a["image_id"] not in drop]
        for im in g["images"]:
            n = cnt.get(im["id"], 0)
            if n == 0:
                continue
            if only and f"{PREFIX}_{Path(im['file_name']).stem}" not in only:
                continue
            if limit and made >= limit:
                break
            res = None
            for attempt in range(30):
                bp = order[sp][cursor[sp] % len(order[sp])]; cursor[sp] += 1
                if bp not in mcache:
                    base = imread(bp); mcache.clear(); mcache[bp] = (base, *blade_mask(base))
                base, fm_, sf = mcache[bp]
                crop, win, flip = random_crop(base, rng)
                res = place(sd, crop, n, bank[sp], rng, crop_mask(fm_, sf, win, flip, crop.shape[:2]), strength, n_cand, keep)
                if res is not None:
                    break
            assert res is not None, im["file_name"]
            img, annots, vis = res
            H, W = img.shape[:2]
            name = f"{PREFIX}_{Path(im['file_name']).stem}"
            cv2.imwrite(str(OUT / "images" / sp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for k, v in enumerate(vis):  # coarse composite | SDXL blended, for review
                cv2.imwrite(str(OUT / "preview" / "pairs" / f"{name}_{k}.jpg"),
                            np.hstack([v["crop"], v["coarse"], v["out"]]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            iid = max((i["id"] for i in coco["images"]), default=-1) + 1
            coco["images"].append(dict(id=iid, file_name=f"{name}.jpg", width=W, height=H))
            yolo, obb, shapes = [], [], []
            for k in annots:
                p = k["poly"]
                x0, y0 = p.min(0); x1, y1 = p.max(0)
                yolo.append(f"{CLS} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                obb.append(f"{CLS} " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in p))
                coco["annotations"].append(dict(id=max((a["id"] for a in coco["annotations"]), default=-1) + 1, image_id=iid, category_id=CLS, iscrowd=0,
                                                bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                                                area=round(float((x1 - x0) * (y1 - y0)), 2),
                                                segmentation=[[round(float(v), 2) for v in p.ravel()]]))
                shapes.append(dict(label=LM_NAME, points=p.tolist(), group_id=None,
                                   description=f"AI-blended synthetic from {k['template']}", shape_type="oriented_rectangle",
                                   flags={}, mask=None))
                rows.append(dict(file=f"{name}.jpg", split=sp, composition_of=im["file_name"], base=bp.name, crop_xywh=win,
                                 hflip=flip, cls=CLASSES[CLS], strength=strength, keep=keep,
                                 **{kk: vv for kk, vv in k.items() if kk != "poly"}))
            (OUT / "labels" / sp / f"{name}.txt").write_text("\n".join(yolo) + "\n")
            (OUT / "labels_obb" / sp / f"{name}.txt").write_text("\n".join(obb) + "\n")
            json.dump(dict(version="6.2.0", flags={}, shapes=shapes, imagePath=f"../../images/{sp}/{name}.jpg", imageData=None,
                           imageHeight=H, imageWidth=W), open(OUT / "labelme" / sp / f"{name}.json", "w"), ensure_ascii=False, indent=1)
            made += 1
            print(sp, name, n, bp.name, [a["vis"] for a in annots], flush=True)
        (OUT / "annotations" / f"instances_{sp}.json").write_text(json.dumps(coco, ensure_ascii=False))
    if only:
        with open(OUT / "file_mapping.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if Path(r["file"]).stem not in only] + rows
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    json.dump({p: [b.name for b in v] for p, v in bases.items()}, open(OUT / "bases.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "generate"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick look)")
    ap.add_argument("--strength", type=float, default=0.5, help="SDXL re-draw strength")
    ap.add_argument("--cand", type=int, default=3, help="SDXL candidates per defect")
    ap.add_argument("--lowfreq", action="store_true")
    ap.add_argument("--full", action="store_true", help="re-draw the whole defect, not only its boundary band")
    ap.add_argument("--keep", type=float, default=0.0, help="share of real texture kept in the defect core")
    a = ap.parse_args()
    LOWFREQ = a.lowfreq
    BAND = not a.full
    if a.cmd == "select":
        select()
    else:
        generate(a.limit, a.strength, a.cand, a.keep)
