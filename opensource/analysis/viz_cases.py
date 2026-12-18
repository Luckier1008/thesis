"""Crop galleries of val+test cases: label box (green, rotated original label dashed) vs predictions of the four models.

  analysis/out/cases_loc_error.png   GT where some model is at 0.1<=IoU<0.5 (localisation error)
  analysis/out/cases_label_off.png   GT the models agree on (consensus IoU>=0.85) but the label is off (IoU 0.3-0.7)
  analysis/out/cases_missed.png      GT missed (IoU<0.1) by >=3 models
  analysis/out/cases_fp_bg.png       confident detections far from any label (possible unlabelled defects)
Run in det-dfine after loc_analysis.py and err_breakdown.py.
"""
import csv, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "analysis/out"
ROOT = Path("/home/cw0032/thesis/datasets/blade_defect_det/images")
G = json.loads((CODE / "data/blade_valtest/instances_valtest.json").read_text())
IMS = {i["id"]: i for i in G["images"]}; A = {a["id"]: a for a in G["annotations"]}
M = json.load(open(OUT / "matches.json")); FP = json.load(open(OUT / "fp_background.json"))
MODELS = {"yolov8s": ("YOLOv8s", "#1f77b4"), "yolo26s": ("YOLO26s", "#ff7f0e"), "rtdetr": ("RT-DETRv2-S", "#9467bd"), "dfine": ("D-FINE-S", "#d62728")}
CLS = ["erosion", "coating", "crack"]
SHORT = {"yolov8s": "v8", "yolo26s": "Y26", "rtdetr": "RT", "dfine": "DF"}
ROWS = {m: {r["id"]: r for r in M[m]["valtest"]} for m in MODELS}
_cache = {}


def img(iid):
    if iid not in _cache:
        _cache.clear(); _cache[iid] = Image.open(ROOT / IMS[iid]["file_name"]).convert("RGB")
    return _cache[iid]


def panel(ax, iid, box, title, gts=(), dets=()):
    """box: xywh to centre the crop on. gts: annotation dicts. dets: (model, xywh, score, cls)."""
    im = img(iid); W, H = im.size
    x, y, w, h = box; cx, cy = x + w / 2, y + h / 2
    side = max(4 * max(w, h), 0.035 * max(W, H), 48)
    x0, y0 = max(0, cx - side / 2), max(0, cy - side / 2); x1, y1 = min(W, x0 + side), min(H, y0 + side)
    ax.imshow(im.crop((int(x0), int(y0), int(x1), int(y1))), extent=(int(x0), int(x1), int(y1), int(y0)))
    for a in gts:
        bx, by, bw, bh = a["bbox"]
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="lime", lw=2.2))
        ax.add_patch(Polygon(np.array(a["segmentation"][0]).reshape(-1, 2), fill=False, ec="lime", lw=1, ls="--"))
    for m, (bx, by, bw, bh), s, c in dets:
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=MODELS[m][1], lw=1.3))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7.5)


def gallery(cases, path, suptitle, ncol=4):
    if not cases: print("no cases for", path); return
    n = len(cases); nrow = (n + ncol - 1) // ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.65 * nrow), squeeze=False)
    for ax in axs.flat: ax.axis("off")
    for ax, c in zip(axs.flat, cases): ax.axis("on"); panel(ax, **c)
    handles = [plt.Line2D([], [], c="lime", lw=2.2, label="label (HBB)"), plt.Line2D([], [], c="lime", lw=1, ls="--", label="label (rotated, original)")]
    handles += [plt.Line2D([], [], c=col, lw=1.5, label=name) for name, col in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8, bbox_to_anchor=(.5, 1 - .25 / nrow / 3.65 * 3.65 / 3))
    fig.suptitle(suptitle, fontsize=11, y=1.0)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (3.65 * nrow))); plt.savefig(path, dpi=130, bbox_inches="tight"); plt.close()
    print(len(cases), "->", path)


def gt_case(gid, extra=""):
    a = A[gid]; s = 1024 / max(IMS[a["image_id"]]["width"], IMS[a["image_id"]]["height"])
    dets = [(m, ROWS[m][gid]["pred"], ROWS[m][gid]["score"], a["category_id"]) for m in MODELS if ROWS[m][gid]["pred"] is not None and ROWS[m][gid]["iou"] >= .1]
    ious = " ".join(f"{SHORT[m]}:{ROWS[m][gid]['iou']:.2f}" for m in MODELS)
    others = [b for b in G["annotations"] if b["image_id"] == a["image_id"]]
    return dict(iid=a["image_id"], box=a["bbox"], gts=others, dets=dets,
                title=f"#{gid} {CLS[a['category_id']]} {min(a['bbox'][2:]) * s:.0f}px@1024 {extra}\nIoU {ious}")


st = list(csv.DictReader(open(OUT / "gt_status.csv")))
iou = lambda r: [float(r[f"iou_{m}"]) for m in MODELS]
loc = [int(r["gt_id"]) for r in st if any(.1 <= x < .5 for x in iou(r))]
gallery([gt_case(g) for g in loc], OUT / "cases_loc_error.png", "val+test: labels where at least one model's box is at 0.1 <= IoU < 0.5 (counted wrong only because of IoU)")

off = sorted([r for r in st if r["consensus_iou_models"] != "nan" and float(r["consensus_iou_models"]) >= .85 and .3 <= float(r["consensus_iou_gt"]) < .7],
             key=lambda r: float(r["consensus_iou_gt"]))
gallery([gt_case(int(r["gt_id"]), f"cons/label {float(r['consensus_iou_gt']):.2f}") for r in off[:16]], OUT / "cases_label_off.png",
        "val+test: the four models agree with each other (IoU>=0.85) but disagree with the label (consensus-label IoU 0.3-0.7)")

missed = sorted([r for r in st if sum(x < .1 for x in iou(r)) >= 3], key=lambda r: float(r["short_side_px1024"]))
gallery([gt_case(int(r["gt_id"])) for r in missed], OUT / "cases_missed.png", "val+test: labels missed (IoU<0.1) by at least 3 of the 4 models")

# confident background detections, merged across models (same spot found by several models counts once)
spots = []
for m in MODELS:
    for x in FP[m]:
        for sp in spots:
            b = sp["box"]
            if sp["iid"] == x["image_id"] and abs(b[0] + b[2] / 2 - x["bbox"][0] - x["bbox"][2] / 2) < max(b[2], x["bbox"][2]) and abs(b[1] + b[3] / 2 - x["bbox"][1] - x["bbox"][3] / 2) < max(b[3], x["bbox"][3]):
                sp["dets"].append((m, x["bbox"], x["score"], x["category_id"])); break
        else:
            spots.append(dict(iid=x["image_id"], box=x["bbox"], dets=[(m, x["bbox"], x["score"], x["category_id"])]))
spots.sort(key=lambda s: (-len({d[0] for d in s["dets"]}), -max(d[2] for d in s["dets"])))
fp_cases = []
for s in spots[:20]:
    by = {}
    for d in s["dets"]: by.setdefault(d[0], d)
    lab = " ".join(f"{SHORT[m]}:{CLS[d[3]][:4]} {d[2]:.2f}" for m, d in by.items())
    fp_cases.append(dict(iid=s["iid"], box=s["box"], gts=[b for b in G["annotations"] if b["image_id"] == s["iid"]], dets=s["dets"],
                         title=f"{IMS[s['iid']]['file_name']}\n{lab}"))
gallery(fp_cases, OUT / "cases_fp_bg.png", "val+test: confident detections with no label nearby (IoU<0.1 with every label) - unlabelled defects or real false alarms?")
