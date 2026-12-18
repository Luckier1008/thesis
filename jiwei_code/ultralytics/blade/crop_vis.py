"""Checks, statistics and figures for the scale-aware crop (crop_aug.py) on the blade_defect_det train split.

Writes runs/blade_r3/crop_vis/{stats.json, scale_hist.png, anchor_pos.png, examples.jpg}.
"""
import json, random, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_aug import (enable_crop, negative_window, positive_window, short_side, to_int_window,  # noqa: E402
                      window_labels)
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data import build_yolo_dataset  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402

DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"
OUT = Path(__file__).resolve().parent.parent / "runs" / "blade_r3" / "crop_vis"
OUT.mkdir(parents=True, exist_ok=True)
S, MAX_UP, N = 1024, 2.0, 4000
NAMES = ["erosion", "coating", "crack"]

data = check_det_dataset(DATA)
ds = build_yolo_dataset(get_cfg(overrides={"imgsz": S, "data": DATA}), data["train"], 8, data, mode="train")
enable_crop(ds, "scale", neg=0.1)
pos_imgs = [i for i, o in enumerate(ds.obb) if len(o)]
rng = random.Random(0)


def overlaps(p, win):
    """Independent check: rotated box and window share positive area (OpenCV convex intersection)."""
    x0, y0, x1, y1 = win
    r = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    a, _ = cv2.intersectConvexConvex(p.astype(np.float32), r)
    return a > 1e-6


# ---------------------------------------------------------------- motivation: full-image scale of every defect
full_short, full_cls = [], []
for i in pos_imgs:
    H, W = ds.labels[i]["shape"]
    for p, c in zip(ds.obb[i], ds.labels[i]["cls"].reshape(-1)):
        full_short.append(short_side(p) * S / max(W, H)); full_cls.append(int(c))
full_short, full_cls = np.array(full_short), np.array(full_cls)
big = np.array([max(ds.labels[i]["shape"]) > 2000 for i in pos_imgs for _ in ds.obb[i]])
stats = {"n_boxes": int(len(full_short)), "full_short_lt8": float((full_short < 8).mean()),
         "full_short_lt4": float((full_short < 4).mean()), "full_short_lt8_big_images": float((full_short[big] < 8).mean()),
         "full_short_median": float(np.median(full_short)), "n_big_boxes": int(big.sum()),
         "full_short_lt8_per_class": {NAMES[c]: float((full_short[full_cls == c] < 8).mean()) for c in range(3)}}

# ---------------------------------------------------------------- crop sampling per mode (geometry only)
modes = {"A0 full image": None, "A1 fixed 1024": "fixed", "A2 random size": "random", "A3 scale-aware": "scale"}
anchor_short, all_short = {}, {}
for title, mode in modes.items():
    a_s, all_s, rel, n_full, n_clamped, n_cut_boxes, n_lab, n_small_frac, miss, t_ok, t_n = [], [], [], 0, 0, 0, 0, 0, 0, 0, 0
    for _ in range(N):
        i = rng.choice(pos_imgs)
        H, W = ds.labels[i]["shape"]
        polys = ds.obb[i]
        k = rng.randrange(len(polys))
        win, info = (None, {}) if mode is None else positive_window(polys, k, W, H, S, mode, rng, MAX_UP)
        if win is None:
            n_full += mode is not None
            r = S / max(W, H)
            a_s.append(short_side(polys[k]) * r)
            all_s += [short_side(p) * r for p in polys]
            continue
        win = to_int_window(win, W, H)
        x0, y0, x1, y1 = win
        r = min(S / max(x1 - x0, y1 - y0), MAX_UP)
        lo, hi = polys[k].min(0), polys[k].max(0)
        assert lo[0] >= x0 - 1 and lo[1] >= y0 - 1 and hi[0] <= x1 + 1 and hi[1] <= y1 + 1, "anchor not inside window"
        idx, boxes, frac, cut = window_labels(polys, win)
        for j, p in enumerate(polys):  # requirement 2: every defect the window touches has a label
            if overlaps(p, win) and j not in idx:
                miss += 1
        n_lab += len(idx); n_cut_boxes += int(cut.sum()); n_small_frac += int((frac < 0.1).sum())
        n_clamped += bool(info.get("clamped"))
        a_s.append(short_side(polys[k]) * r)
        all_s += [short_side(polys[j]) * r for j in idx[~cut]]
        rel.append(((lo + hi) / 2 - (x0, y0)) / (x1 - x0, y1 - y0))
        if mode == "scale" and not info["clamped"]:
            t_n += 1; t_ok += 8 - 0.5 <= short_side(polys[k]) * r <= 32 + 0.5
    anchor_short[title], all_short[title] = np.array(a_s), np.array(all_s)
    st = {"anchor_short_median": float(np.median(a_s)), "anchor_short_lt8": float((np.array(a_s) < 8).mean()),
          "all_short_lt8": float((np.array(all_s) < 8).mean())}
    if mode:
        rel = np.array(rel)
        st.update(full_image_fallback=n_full / N, clamped=n_clamped / N, labels_per_crop=n_lab / max(1, N - n_full),
                  cut_box_share=n_cut_boxes / max(1, n_lab), cut_lt10pct_share=n_small_frac / max(1, n_lab),
                  unlabelled_touching=miss, anchor_rel_pos_std=rel.std(0).tolist(),
                  anchor_centre_in_middle_10pct=float((np.abs(rel - 0.5) < 0.05).all(1).mean()))
        if mode == "scale":
            st["t_reached_when_unclamped"] = t_ok / max(1, t_n)
        np.save(OUT / f"rel_{mode}.npy", rel)
    assert miss == 0, f"{title}: {miss} touching defects without label"
    stats[title] = st
    print(title, json.dumps(st))

# ---------------------------------------------------------------- negative windows
n_neg, n_fail = 0, 0
for _ in range(N):
    i = rng.randrange(len(ds.obb))
    H, W = ds.labels[i]["shape"]
    win = negative_window(ds.obb[i], W, H, S, rng, MAX_UP)
    if win is None:
        n_fail += 1; continue
    n_neg += 1
    w = to_int_window(win, W, H)
    assert not any(overlaps(p, w) for p in ds.obb[i]), "negative window touches a defect"
    assert len(window_labels(ds.obb[i], w)[0]) == 0
stats["negative"] = {"found": n_neg / N, "fallback_to_positive": n_fail / N}
print("negative", stats["negative"])
(OUT / "stats.json").write_text(json.dumps(stats, indent=1))

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for f in font_manager.findSystemFonts():
    if "NotoSerifCJK" in f or "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
np.savez(OUT / "anchor_short.npz", **{k.split()[0]: v for k, v in anchor_short.items()})
ZH = {"A0 full image": "A0 原始全图", "A1 fixed 1024": "A1 固定 1024 裁剪", "A2 random size": "A2 随机尺寸裁剪",
      "A3 scale-aware": "A3 旋转框尺度感知裁剪"}

bins = np.logspace(np.log10(0.3), np.log10(300), 50)
fig, ax = plt.subplots(figsize=(7, 4))
for (title, v), col in zip(anchor_short.items(), ["#666666", "#4C72B0", "#DD8452", "#55A868"]):
    ax.hist(np.clip(v, 0.3, 300), bins=bins, histtype="step", lw=1.8, color=col, density=True,
            label=f"{ZH[title]}（<8 px：{100 * (v < 8).mean():.0f}%）")
ax.axvline(8, ls="--", c="k", lw=0.8); ax.axvline(32, ls=":", c="k", lw=0.8)
ax.set_xscale("log"); ax.set_xlabel("锚定缺陷旋转框短边在网络输入中的像素数（px，对数坐标）"); ax.set_ylabel("概率密度")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "scale_hist.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(9, 3))
for ax, mode in zip(axs, ["fixed", "random", "scale"]):
    rel = np.load(OUT / f"rel_{mode}.npy")
    ax.hist2d(rel[:, 0], rel[:, 1], bins=20, range=[[0, 1], [0, 1]], cmap="viridis")
    ax.set_title({"fixed": "A1 固定", "random": "A2 随机尺寸", "scale": "A3 尺度感知"}[mode]); ax.set_aspect("equal")
    ax.invert_yaxis()
fig.suptitle("锚定缺陷中心在切片内的相对位置分布"); fig.tight_layout(); fig.savefig(OUT / "anchor_pos.png", dpi=200)
plt.close(fig)

# example crops through the real dataset path (image read, crop, resize, labels)
cols = [(0, 0, 255), (0, 200, 255), (255, 0, 0)]
tiles = []
big_imgs = [i for i in pos_imgs if max(ds.labels[i]["shape"]) > 2000]
multi = max(big_imgs, key=lambda i: len(ds.obb[i]))  # densest large image: same image cropped 4 times
plan = [(multi, "scale")] * 4 + [(i, "scale") for i in rng.sample(big_imgs, 2)] + [(i, "neg") for i in rng.sample(big_imgs, 2)]
for i, kind in plan:
    H, W = ds.labels[i]["shape"]
    for _ in range(50):
        if kind == "scale":
            win, _ = positive_window(ds.obb[i], rng.randrange(len(ds.obb[i])), W, H, S, "scale", rng, MAX_UP)
        else:
            win = negative_window(ds.obb[i], W, H, S, rng, MAX_UP)
        if win is not None:
            break
    if win is None:
        continue
    lab = ds.crop_label(i, win)
    im = np.ascontiguousarray(lab["img"]).copy()
    inst = lab["instances"]; inst.denormalize(im.shape[1], im.shape[0]); inst.convert_bbox("xyxy")
    for b, c in zip(inst.bboxes, lab["cls"].reshape(-1)):
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), cols[int(c)], 3)
    txt = "negative" if not len(inst.bboxes) else f"{len(inst.bboxes)} labels"
    cv2.rectangle(im, (0, 0), (40 + 30 * len(txt), 60), (0, 0, 0), -1)
    cv2.putText(im, txt, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    t = np.full((S, S, 3), 114, np.uint8); t[: im.shape[0], : im.shape[1]] = im
    tiles.append(cv2.resize(t, (400, 400)))
while len(tiles) % 4:
    tiles.append(np.full((400, 400, 3), 114, np.uint8))
grid = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
cv2.imwrite(str(OUT / "examples.jpg"), grid)
print("written", OUT)
