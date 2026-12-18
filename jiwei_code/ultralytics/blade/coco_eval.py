"""Unified COCOeval on the blade_defect_det val split for Ultralytics runs, plus false-positive statistics.

Protocol (same as opensource/collect_results_r3.py): full image, imgsz 1024, conf 0.001, iou 0.7, max_det 100,
faster_coco_eval; COCO small/medium/large use the annotation area of the original image.
False positives at conf >= 0.25: greedy per image and class, a prediction matching an unmatched GT at IoU >= 0.5 is a TP;
an FP whose IoU with every GT (any class) is < 0.1 is a background FP.

Usage: python blade/coco_eval.py crop_a0 crop_a1 ... [--out runs/blade_r3/coco_eval_crop.json]
"""
import argparse, json
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
GT = str(DS / "annotations/instances_val.json")
RUNS = Path(__file__).resolve().parent.parent / "runs" / "blade_r3"
CLS = ["erosion", "coating", "crack"]


def ap(p, iou=None, k=None, area=0):
    p = p[:, :, :, area, -1]
    if iou is not None:
        p = p[iou:iou + 1]
    if k is not None:
        p = p[:, :, k:k + 1]
    p = p[p > -1]
    return round(100 * float(p.mean()), 1)


def iou(a, b):
    """IoU matrix of xywh boxes a (n, 4) and b (m, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    a2, b2 = a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:]
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a2[:, None], b2[None])
    inter = np.clip(rb - lt, 0, None).prod(2)
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def fp_stats(gt, dets, conf=0.25):
    by_img = {}
    for d in dets:
        if d["score"] >= conf:
            by_img.setdefault(d["image_id"], []).append(d)
    tp = fp = bg = 0
    n_gt = len(gt.dataset["annotations"])
    for im in gt.dataset["images"]:
        g = [a for a in gt.dataset["annotations"] if a["image_id"] == im["id"]]
        ds = sorted(by_img.get(im["id"], []), key=lambda d: -d["score"])
        used = set()
        for d in ds:
            cand = [(j, a) for j, a in enumerate(g) if a["category_id"] == d["category_id"] and j not in used]
            best = max(cand, key=lambda ja: iou([d["bbox"]], [ja[1]["bbox"]])[0, 0], default=None)
            if best is not None and iou([d["bbox"]], [best[1]["bbox"]])[0, 0] >= 0.5:
                used.add(best[0]); tp += 1
            else:
                fp += 1
                bg += not g or iou([d["bbox"]], [a["bbox"] for a in g]).max() < 0.1
    n = len(gt.dataset["images"])
    return {"conf": conf, "TP": tp, "FP": fp, "FP_background": int(bg), "FP_per_img": round(fp / n, 3),
            "FP_bg_per_img": round(bg / n, 3), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / n_gt, 4)}


def evaluate(name, imgsz=1024, weights="best"):
    gt = COCO(GT)
    m = YOLO(str(RUNS / name / "weights" / f"{weights}.pt"))
    dets = []
    for im in gt.dataset["images"]:
        r = m.predict(str(DS / "images/val" / im["file_name"]), imgsz=imgsz, conf=0.001, iou=0.7, max_det=100,
                      verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    out = RUNS / f"{name}_val" / ("coco_dets.json" if weights == "best" else f"coco_dets_{weights}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dets))
    e = COCOeval_faster(gt, gt.loadRes(str(out)), "bbox")
    e.evaluate(); e.accumulate()
    P = np.asarray(e.eval["precision"])
    row = {"mAP50": ap(P, 0), "mAP50_95": ap(P), "mAP75": ap(P, 5), "AP_small": ap(P, area=1),
           "AP_medium": ap(P, area=2), "AP_large": ap(P, area=3),
           **{f"AP50_{c}": ap(P, 0, k) for k, c in enumerate(CLS)}, **{f"AP_{c}": ap(P, None, k) for k, c in enumerate(CLS)}}
    row["fp"] = fp_stats(gt, dets)
    # training curve: best epoch and mean +- std of mAP50-95 over the last 50 epochs (Ultralytics metric)
    csv = RUNS / name / "results.csv"
    if csv.exists():
        import pandas as pd
        df = pd.read_csv(csv)
        col = [c for c in df.columns if "mAP50-95" in c][0]
        row["best_epoch"], row["best_ul_map"] = int(df.loc[df[col].idxmax(), "epoch"]), round(100 * df[col].max(), 2)
        row["last50_mean"], row["last50_std"] = round(100 * df[col].tail(50).mean(), 2), round(100 * df[col].tail(50).std(), 2)
        row["train_min"] = round(df["time"].iloc[-1] / 60, 1) if "time" in df else None
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=str(RUNS / "coco_eval_crop.json"))
    p.add_argument("--weights", default="best", choices=["best", "last"])
    a = p.parse_args()
    rows = {}
    for n in a.runs:
        rows[n] = evaluate(n, weights=a.weights)
        print(n, json.dumps(rows[n]), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
