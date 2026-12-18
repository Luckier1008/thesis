"""Round 3, all models: val-set COCO metrics of every model trained on the 2026-12-15 dataset, one protocol.

Accuracy: one COCOeval for everyone (as in collect_results_r3.py)
  - YOLO family: best.pt predictions on images/val (imgsz 1024, conf 0.001, iou 0.7, max_det 100) -> COCOeval
  - RT-DETRv2 / D-FINE: eval.pth saved by --test-only on val
Params: logs/params_r3.jsonl, parameters of the modules that run in one deploy-mode inference forward
Latency: logs/bench_r3.jsonl, median over interleaved rounds; forward only, batch 1, 1024x1024, FP32, RTX 5070
Last-50: mean +- std of Ultralytics-val mAP50-95 over epochs 151-200 (YOLO family only; a stability reference)

Run in det-yolo with PYTHONPATH=/home/cw0032/thesis/jiwei_code/ultralytics (HFP/SDP live there).
"""

import json
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import torch
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

CODE = Path(__file__).resolve().parent
DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
GT = str(DS / "annotations/instances_val.json")
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
Y = Path("/home/cw0032/thesis/jiwei_code/ultralytics/runs/blade_r3")
MODELS = [  # name, kind, source, key in the params / bench logs
    ("YOLOv8s", "yolo", Y / "yolov8s/weights/best.pt", "yolov8s"),
    ("YOLO26s", "yolo", Y / "yolo26s/weights/best.pt", "yolo26s"),
    ("YOLO26s-P2", "yolo", Y / "yolo26s-p2/weights/best.pt", "yolo26s-p2"),
    ("YOLO26s-HSFPN", "yolo", Y / "yolo26s-hsfpn/weights/best.pt", "yolo26s-hsfpn"),
    ("YOLO26s-HSFPN-LFM", "yolo", Y / "yolo26s-hsfpn-lfm/weights/best.pt", "yolo26s-hsfpn-lfm"),
    ("YOLO26s-P2-HSFPN", "yolo", Y / "yolo26s-p2-hsfpn/weights/best.pt", "yolo26s-p2-hsfpn"),
    ("RT-DETRv2-S (R18)", "detr", CODE / "RT-DETR/rtdetrv2_pytorch/output/blade_r3/rtdetrv2_r18vd/eval.pth", "rtdetrv2_r18vd"),
    ("D-FINE-S", "detr", CODE / "D-FINE/output/blade_r3/dfine_hgnetv2_s/eval.pth", "dfine_hgnetv2_s"),
]


def ap(prec, iou=None, k=None, area=0):
    """Mean precision over recall for one IoU index / class index / area range (0 all, 1 small, 2 medium, 3 large)."""
    p = prec[:, :, :, area, -1]  # maxDets=100
    if iou is not None:
        p = p[iou : iou + 1]
    if k is not None:
        p = p[:, :, k : k + 1]
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def precision_of(kind, src):
    if kind == "detr":
        return np.asarray(torch.load(src, map_location="cpu", weights_only=False)["precision"])
    gt = COCO(GT)
    m = YOLO(str(src))
    dets = []
    for im in gt.dataset["images"]:
        r = m.predict(str(DS / "images/val" / im["file_name"]), imgsz=1024, conf=0.001, iou=0.7, max_det=100, verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    out = src.parents[2] / f"{src.parents[1].name}_val/coco_dets.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dets))
    e = COCOeval_faster(gt, gt.loadRes(str(out)), "bbox")
    e.evaluate()
    e.accumulate()
    return np.asarray(e.eval["precision"])


params = {r["key"]: r for r in map(json.loads, (CODE / "logs/params_r3.jsonl").read_text().splitlines())}
lat = {}
for r in map(json.loads, (CODE / "logs/bench_r3.jsonl").read_text().splitlines()):
    for *_, k in MODELS:
        if f"/{k}/" in r["weights"]:
            lat.setdefault(k, []).append(r["latency_ms"])

rows = []
for name, kind, src, key in MODELS:
    P = precision_of(kind, src)
    row = {"model": name, "mAP50": ap(P, iou=0), "mAP50_95": ap(P), "mAP75": ap(P, iou=5), "AP_small": ap(P, area=1),
           "AP_medium": ap(P, area=2)}
    row |= {f"AP50_{c}": ap(P, iou=0, k=i) for i, c in enumerate(CLASSES)}
    row |= {f"AP50_95_{c}": ap(P, k=i) for i, c in enumerate(CLASSES)}
    row |= {"params_M": params[key]["params_infer_M"], "latency_ms": median(lat[key]), "latency_runs": len(lat[key])}
    if kind == "yolo":
        d = pd.read_csv(src.parents[1] / "results.csv")
        d.columns = [c.strip() for c in d.columns]
        tail = d["metrics/mAP50-95(B)"].iloc[-50:]
        row |= {"last50_mAP50_95": float(tail.mean()), "last50_std": float(tail.std())}
    rows.append(row)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k != "model"})

(CODE / "results_r3_all.json").write_text(json.dumps(rows, indent=2))
pct = lambda v: f"{100 * v:.1f}"
hdr = ["Model", "mAP50", "mAP50:95", "mAP75", "AP_S", "AP_M", "AP50 ero", "AP50 coat", "AP50 crack",
       "AP ero", "AP coat", "AP crack", "Last-50 mAP50:95", "Params (M)", "Latency (ms)", "FPS"]
lines = ["# blade_defect_det (2026-12-15 version), all round-3 models: val split (166 images, 353 boxes)", "",
         "COCO bbox metrics (%) from one COCOeval, input 1024, COCO-pretrained, 200 epochs, best-on-val checkpoint, seed 0.",
         "AP ero/coat/crack = per-class AP50:95. AP_S/AP_M = COCO small (<32^2) / medium area ranges, IoU 0.5:0.95.",
         "Last-50 = mean ± std of Ultralytics-val mAP50:95 over epochs 151-200 (different evaluator, compare within YOLO only).",
         "Params = modules run in a deploy-mode forward. Latency = median, forward only, batch 1, 1024x1024, FP32, RTX 5070.",
         "No held-out test split in this version, so these are val numbers of val-selected checkpoints.", "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    vals = [r["mAP50"], r["mAP50_95"], r["mAP75"], r["AP_small"], r["AP_medium"]]
    vals += [r[f"AP50_{c}"] for c in CLASSES] + [r[f"AP50_95_{c}"] for c in CLASSES]
    l50 = f"{pct(r['last50_mAP50_95'])} ± {pct(r['last50_std'])}" if "last50_mAP50_95" in r else "-"
    lines.append("| " + " | ".join([r["model"], *map(pct, vals), l50, f"{r['params_M']:.2f}", f"{r['latency_ms']:.2f}",
                                    f"{1000 / r['latency_ms']:.0f}"]) + " |")
(CODE / "results_r3_all.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
