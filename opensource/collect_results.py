"""Collect test-set results of the 4 baselines into results.md / results.json.

All accuracy numbers are COCO bbox metrics on datasets/blade_defect_det test split:
  - YOLO: COCOeval on detections exported by yolo_coco_pred.py
  - RT-DETR / D-FINE: the COCOeval `eval` dict each repo saves with --test-only (eval.pth)
Speed/params come from logs/bench.jsonl written by benchmark.py.
Run in the det-rtdetr env (torch + faster_coco_eval).
"""
import json
from pathlib import Path

import numpy as np
import torch
from faster_coco_eval import COCO, COCOeval_faster

CODE = Path(__file__).resolve().parent
GT = "/home/cw0032/thesis/datasets/blade_defect_det/annotations/instances_test.json"
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]

MODELS = [  # name, kind, source
    ("YOLOv8s", "yolo", CODE / "ultralytics/runs/blade/yolov8s_test/coco_dets.json"),
    ("YOLO26s", "yolo", CODE / "ultralytics/runs/blade/yolo26s_test/coco_dets.json"),
    ("RT-DETRv2-S (R18)", "detr", CODE / "RT-DETR/rtdetrv2_pytorch/output/blade/rtdetrv2_r18vd_test/eval.pth"),
    ("D-FINE-S", "detr", CODE / "D-FINE/output/blade/dfine_hgnetv2_s_test/eval.pth"),
]
BENCH_KEY = ["yolov8s", "yolo26s", "rtdetrv2_r18vd", "dfine_hgnetv2_s"]


def ap(prec, iou=None, k=None):
    """prec: [T,R,K,A,M]; area=all (0), maxDets=100 (-1)."""
    p = prec[:, :, :, 0, -1]
    if iou is not None:
        p = p[iou:iou + 1]
    if k is not None:
        p = p[:, :, k:k + 1]
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def precision_of(kind, src):
    if kind == "detr":
        return np.asarray(torch.load(src, map_location="cpu", weights_only=False)["precision"])
    gt = COCO(GT)
    dt = gt.loadRes(str(src))
    e = COCOeval_faster(gt, dt, "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    return np.asarray(e.eval["precision"])


bench = {}
bf = CODE / "logs/bench.jsonl"
if bf.exists():
    for line in bf.read_text().splitlines():
        r = json.loads(line)
        for k in BENCH_KEY:
            if f"/{k}/" in r["weights"]:
                bench[k] = r

rows = []
for (name, kind, src), bk in zip(MODELS, BENCH_KEY):
    if not src.exists():
        print(f"[skip] {name}: {src} missing"); continue
    P = precision_of(kind, src)
    row = {"model": name, "mAP50": ap(P, iou=0), "mAP50_95": ap(P), "mAP75": ap(P, iou=5),
           **{f"AP50_{c}": ap(P, iou=0, k=i) for i, c in enumerate(CLASSES)},
           **{k: bench.get(bk, {}).get(k) for k in ("params_M", "latency_ms", "fps")}}
    rows.append(row)

(CODE / "results.json").write_text(json.dumps(rows, indent=2))
f = lambda v: "-" if v is None else (f"{100 * v:.1f}" if isinstance(v, float) and v <= 1 else f"{v}")
hdr = ["Model", "mAP50", "mAP50:95", "mAP75", "AP50 erosion", "AP50 coating", "AP50 crack", "Params (M)", "Latency (ms)", "FPS"]
lines = ["# blade_defect_det — test split (35 images, 56 boxes)", "",
         "COCO bbox metrics (%), input 1024, COCO-pretrained, 200 epochs, best-on-val checkpoint.",
         "Latency: forward only, batch 1, 1024x1024, FP32, RTX 5070 (no NMS / post-processing).", "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    vals = [r["mAP50"], r["mAP50_95"], r["mAP75"]] + [r[f"AP50_{c}"] for c in CLASSES]
    lines.append("| " + " | ".join([r["model"]] + [f(v) for v in vals] +
                                   [f(r["params_M"]), f(r["latency_ms"]), f(r["fps"])]) + " |")
(CODE / "results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
