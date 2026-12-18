"""Double the leading_edge_erosion class of blade_defect_det with AI-blended synthetic defects.

Same SDXL-inpainting pipeline as build_cd_aigen.py (coarse ratio composite of a reshaped real defect, SDXL
re-draws the boundary band, colour/noise matched, re-labelled from the colour difference), with placement
following what the real leading-edge-erosion samples look like:
  * the long axis of a defect runs along the blade span (blade axis +- a few degrees);
  * defects sit on the leading-edge line: either close to the blade silhouette (blade seen side-on) or on the
    middle ridge of the blade (leading edge facing the camera);
  * several defects in one image usually lie in a chain along that same line.
For every original image with leading_edge_erosion, one synthetic image `leegen_<stem>.jpg` with the same number
of class-0 boxes (and nothing else) is made in the same split; defects and backgrounds never cross splits.

  python build_lee_aigen.py select                 # extract candidates -> selection/sheet_*.jpg
  (edit selection/selected.json)
  python build_lee_aigen.py generate [--limit N]   # synthesise (needs GPU)
  python build_lee_aigen.py check                  # counts, label consistency, vis/, labelme_view/, README.md
Run with /home/cw0032/thesis/.venv-inpaint/bin/python.  Output: datasets/blade_defect_det_lee_aigen
"""
import argparse, csv, json, math, shutil, time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import build_cd_aigen as cd

ROOT = cd.ROOT
OUT = ROOT / "blade_defect_det_lee_aigen"
SRC = ROOT / "blade_defect_det"
CLS = 0
SPLITS = cd.SPLITS
CLASSES = cd.CLASSES
PROMPT = ("close-up drone inspection photo of a white wind turbine blade, leading edge erosion damage, eroded and "
          "chipped paint along the leading edge exposing dark grey laminate, small pits, irregular jagged edges, "
          "realistic, high detail, sharp focus")
NEG = ("text, watermark, cartoon, painting, rust, metal, hole, blood, plant, insect, bird, blurry, smooth, clean, "
       "oversaturated, frame, border")

cd.OUT, cd.SEL, cd.CLS, cd.SEED = OUT, OUT / "selection", CLS, 2028
cd.PREFIX, cd.LM_NAME, cd.PROMPT, cd.NEG = "leegen", "Leading Edge Erosion", PROMPT, NEG
cd.WIDTH_RANGE = (0.45, 1.0)  # real erosion is a slender streak along the span: never widen


# ------------------------------------------------------------------ placement along the leading edge
def local_axis(m, x, y, r):
    """Blade axis angle (deg, image coords) from the PCA of the blade mask around (x, y)."""
    ys, xs = np.where(m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1])
    if len(xs) < 50:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    _, sv, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    if sv[0] < 1.3 * sv[1]:  # no clear direction (blade end, blob)
        return None
    return math.degrees(math.atan2(vt[0][1], vt[0][0]))


stat = Counter()


def lee_place(sd, img, n, tpls, rng, mask, strength, n_cand, keep):
    H, W = img.shape[:2]
    msm, s = mask
    m = (msm > 0).astype(np.uint8)
    if m.sum() < 1500:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    hw = float(dt.max())
    k = 2 * int(hw) + 1
    ridge = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    dtn = dt / np.maximum(ridge, 1)  # 0 at the silhouette, 1 on the blade's middle line (local)
    zones = {"edge": np.where((dtn > 0.05) & (dtn < 0.35) & (m > 0)), "ridge": np.where((dtn > 0.6) & (m > 0))}
    inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    r_ax = max(int(3 * hw), 30)
    maxside = max(H, W)
    occ = np.zeros((H, W), np.uint8)
    out = img.copy()
    annots, vis = [], []
    prev = None  # (cx, cy, axis, L, mode) of the last placed defect, for chains
    for _ in range(n):
        done = False
        for tries in range(60):
            t = tpls[int(rng.integers(len(tpls)))]
            chain = prev is not None and rng.random() < 0.6 and tries < 40
            if chain:
                px, py, ax, pL, mode = prev
                d = (pL * rng.uniform(0.9, 2.5)) * (1 if rng.random() < 0.5 else -1)
                lat = rng.normal(0, 0.15 * pL)
                th = math.radians(ax)
                cx = int(px + d * math.cos(th) - lat * math.sin(th)); cy = int(py + d * math.sin(th) + lat * math.cos(th))
                if not (0 <= cx < W and 0 <= cy < H):
                    continue
            else:
                mode = "edge" if rng.random() < 0.45 else "ridge"
                zy, zx = zones[mode]
                if len(zx) == 0:
                    continue
                j = int(rng.integers(len(zx))); cx, cy = int(zx[j] / s), int(zy[j] / s)
            sx, sy = min(int(cx * s), m.shape[1] - 1), min(int(cy * s), m.shape[0] - 1)
            ax = local_axis(m, sx, sy, r_ax)
            if ax is None or not m[sy, sx]:
                continue
            blade_w_loc = 2 * float(ridge[sy, sx]) / s
            # length relative to the local blade width, as measured on the real samples (median ~0.38)
            L = blade_w_loc * math.exp(rng.uniform(math.log(0.1), math.log(0.8))) * 0.97 ** tries
            L = float(max(min(L, 2.0 * t["pca"][2]), 14))  # never upscale a template more than 2x
            if L > 0.9 * blade_w_loc:
                continue
            ang = ax + float(np.clip(rng.normal(0, 5), -12, 12)) + (180 if rng.random() < 0.5 else 0)
            ratio, alpha, prm = cd.render_cd(t, rng, L, ang)
            ratio = np.minimum(ratio, 1.0)  # erosion only ever darkens the paint
            stat["render"] += 1
            h, w = alpha.shape
            fy, fx = np.where(alpha > 0.05)
            if len(fx) < 10 or (alpha > 0.1).sum() < 10:
                continue  # template vanished after shrinking
            gx, gy = fx + cx - w // 2, fy + cy - h // 2
            if gx.min() < 0 or gy.min() < 0 or gx.max() >= W or gy.max() >= H:
                continue
            sy_ = np.clip((gy * s).astype(int), 0, m.shape[0] - 1); sx_ = np.clip((gx * s).astype(int), 0, m.shape[1] - 1)
            if (inner[sy_, sx_] == 0).any() or (occ[gy, gx] > 0).any():
                continue
            # the defect must not span the blade: short side well below the local blade width
            if (np.abs((fx - w / 2) * -math.sin(math.radians(ang)) + (fy - h / 2) * math.cos(math.radians(ang))).max() * 2
                    > 0.22 * blade_w_loc):
                continue
            stat["blend"] += 1
            res = cd.blend_defect(sd, out, ratio, alpha, cx, cy, rng, strength, n_cand, keep=keep)
            if res is None:
                stat["rejected"] += 1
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
        prev = (cx, cy, ax, L, mode)
        annots.append(dict(poly=box.astype(float), template=t["src"], length=round(L, 1), cx=cx, cy=cy, mode=mode,
                           chain=bool(chain), blade_axis=round(ax % 180, 1), **prm, **info))
        vis.append(v)
    print(f"  {time.strftime('%H:%M:%S')} {dict(stat)}", flush=True); stat.clear()
    return out, annots, vis


cd.place = lee_place
_load = cd.load_selected


def load_selected():
    bank = _load()
    for sp, ts in bank.items():
        keep = []
        for t in ts:
            r = t["ratio"][t["core"]].mean(1)
            if not (len(r) and float(np.median(r)) < 0.9):
                print("drop light template", t["name"])
            elif t["pca"][2] / t["pca"][3] < 1.8:
                print("drop compact template", t["name"])
            else:
                keep.append(t)
        bank[sp] = keep
    return bank


cd.load_selected = load_selected


# ------------------------------------------------------------------ check, review images, LabelMe folder, README
def coco(root, sp):
    return json.loads((root / "annotations" / f"instances_{sp}.json").read_text())


def counts(g):
    b = Counter(a["category_id"] for a in g["annotations"])
    i = Counter()
    for c in range(3):
        i[c] = len({a["image_id"] for a in g["annotations"] if a["category_id"] == c})
    return b, i


def check():
    errs, table = [], []
    for sp in SPLITS:
        g, o = coco(OUT, sp), coco(SRC, sp)
        nb, ni = counts(g); ob, oi = counts(o)
        if nb[CLS] != ob[CLS] or ni[CLS] != oi[CLS] or set(nb) - {CLS}:
            errs.append(f"{sp}: count mismatch {dict(nb)} {dict(ni)} vs source {dict(ob)} {dict(oi)}")
        table.append((sp, ob[CLS], ob[CLS] + nb[CLS], oi[CLS], oi[CLS] + ni[CLS]))
        by = {}
        for a in g["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        (OUT / "vis" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labelme_view" / sp).mkdir(parents=True, exist_ok=True)
        for im in g["images"]:
            stem = Path(im["file_name"]).stem
            img = cv2.imread(str(OUT / "images" / sp / im["file_name"]))
            if img is None or img.shape[:2] != (im["height"], im["width"]):
                errs.append(f"{sp}/{stem}: image missing or wrong size"); continue
            W, H = im["width"], im["height"]
            yolo = [l.split() for l in (OUT / "labels" / sp / f"{stem}.txt").read_text().split("\n") if l.strip()]
            obb = [l.split() for l in (OUT / "labels_obb" / sp / f"{stem}.txt").read_text().split("\n") if l.strip()]
            lm = json.loads((OUT / "labelme" / sp / f"{stem}.json").read_text())
            anns = by.get(im["id"], [])
            if not (len(yolo) == len(obb) == len(anns) == len(lm["shapes"])):
                errs.append(f"{sp}/{stem}: box count differs between formats")
            for y, ob_, a in zip(yolo, obb, anns):
                p = np.array(list(map(float, ob_[1:]))).reshape(4, 2) * [W, H]
                if int(y[0]) != CLS or int(ob_[0]) != CLS or a["category_id"] != CLS:
                    errs.append(f"{sp}/{stem}: wrong class")
                if (p < -0.5).any() or (p[:, 0] > W + 0.5).any() or (p[:, 1] > H + 0.5).any():
                    errs.append(f"{sp}/{stem}: box outside image")
            v = img.copy(); th = max(2, max(W, H) // 600)
            for a in anns:
                cv2.polylines(v, [np.array(a["segmentation"][0]).reshape(-1, 2).astype(np.int32)], True, (0, 140, 255), th)
            cv2.imwrite(str(OUT / "vis" / sp / f"{stem}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 88])
            # LabelMe review folder: image + json side by side
            shutil.copy2(OUT / "images" / sp / im["file_name"], OUT / "labelme_view" / sp / im["file_name"])
            lm["imagePath"] = im["file_name"]
            (OUT / "labelme_view" / sp / f"{stem}.json").write_text(json.dumps(lm, ensure_ascii=False, indent=1))
    rows = "".join(f"| {sp} | {a} → {b} | {c} → {d} |\n" for sp, a, b, c, d in table)
    (OUT / "README.md").write_text(f"""# blade_defect_det_lee_aigen

AI 融合生成的 leading_edge_erosion（前缘腐蚀）扩充集，由 `../build_lee_aigen.py` 生成，**尚未合并**进 `../blade_defect_det`。

| split | leading_edge_erosion 框数（原 → 合并后） | 含该类图片数（原 → 合并后） |
|---|---|---|
{rows}
方法：从同一划分的真实前缘腐蚀样本中挑选典型缺陷（`selection/selected.json`），做长度/宽度/剪切/弹性形变/膨胀腐蚀等变换，
按真实样本的特点放到正常叶片图上：长轴沿叶片展向，位于前缘线上（叶片侧视时贴近轮廓边缘，正视时位于叶片中线），
同一图中多个缺陷常沿同一条线成串分布。先按比值粗合成，再用本地 SDXL Inpainting 重绘缺陷边界带，匹配颜色和噪声，
最后按与原背景的色差重新求旋转框。

每张含 leading_edge_erosion 的原图对应一张合成图（`leegen_<原图名>.jpg`），放入相同数量的该类缺陷（不含其它类别）。
缺陷模板与背景图在 train / val / test 之间不交叉。

- `labelme_view/{{split}}/` 图片与 LabelMe json 同目录，可直接用 LabelMe 打开审阅
- `images/ labels/ labels_obb/ labelme/ annotations/` 与原数据集格式一致
- `vis/{{split}}/` 画框整图，`preview/pairs/` 原背景 | 粗合成 | SDXL 融合结果
- `file_mapping.csv` 每个缺陷的来源模板、背景、变换参数、seed
""", encoding="utf-8")
    for r in table:
        print(*r)
    print("errors:", len(errs)); [print(" ", e) for e in errs[:30]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "generate", "check"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick look)")
    ap.add_argument("--strength", type=float, default=0.5, help="SDXL re-draw strength")
    ap.add_argument("--cand", type=int, default=3, help="SDXL candidates per defect")
    a = ap.parse_args()
    if a.cmd == "select":
        cd.select()
    elif a.cmd == "generate":
        cd.generate(a.limit, a.strength, a.cand, 0.0)
    else:
        check()
