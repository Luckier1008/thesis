"""Round 3: collect val-set results (2026-12-15 dataset, val = 166 images) of the 4 baselines
into results_r3.md / results_r3.json. All numbers from the same COCOeval:
  - YOLO: best.pt predictions on images/val (conf 0.001, iou 0.7, max_det 100) -> COCOeval
  - RT-DETR / D-FINE: eval.pth saved by --test-only on val (run_r3.sh)
Params / latency are architecture-only and reused from logs/bench.jsonl (round 1).
Run in det-yolo env.
"""
import json
from pathlib import Path

import numpy as np
import torch
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

CODE = Path(__file__).resolve().parent
DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
GT = str(DS / "annotations/instances_val.json")
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
Y = CODE / "ultralytics/runs/blade_r3"
MODELS = [  # name, kind, source, bench key
    ("D-FINE-S", "detr", CODE / "D-FINE/output/blade_r3/dfine_hgnetv2_s/eval.pth", "dfine_hgnetv2_s"),
    ("RT-DETRv2-S (R18)", "detr", CODE / "RT-DETR/rtdetrv2_pytorch/output/blade_r3/rtdetrv2_r18vd/eval.pth", "rtdetrv2_r18vd"),
    ("YOLOv8s", "yolo", Y / "yolov8s/weights/best.pt", "yolov8s"),
    ("YOLO26s", "yolo", Y / "yolo26s/weights/best.pt", "yolo26s"),
]


def ap(prec, iou=None, k=None):
    p = prec[:, :, :, 0, -1]  # area=all, maxDets=100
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
    m = YOLO(str(src))
    dets = []
    for im in gt.dataset["images"]:
        r = m.predict(str(DS / "images/val" / im["file_name"]), imgsz=1024, conf=0.001, iou=0.7,
                      max_det=100, verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    out = src.parents[2] / f"{src.parents[1].name}_val/coco_dets.json"
    out.write_text(json.dumps(dets))
    e = COCOeval_faster(gt, gt.loadRes(str(out)), "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    return np.asarray(e.eval["precision"])


bench = {}
for line in (CODE / "logs/bench.jsonl").read_text().splitlines():
    r = json.loads(line)
    for *_, k in MODELS:
        if f"/{k}/" in r["weights"]:
            bench[k] = r

rows = []
for name, kind, src, bk in MODELS:
    P = precision_of(kind, src)
    rows.append({"model": name, "mAP50": ap(P, iou=0), "mAP50_95": ap(P), "mAP75": ap(P, iou=5),
                 **{f"AP50_{c}": ap(P, iou=0, k=i) for i, c in enumerate(CLASSES)},
                 **{k: bench.get(bk, {}).get(k) for k in ("params_M", "latency_ms", "fps")}})

(CODE / "results_r3.json").write_text(json.dumps(rows, indent=2))
f = lambda v: "-" if v is None else (f"{100 * v:.1f}" if isinstance(v, float) and v <= 1 else f"{v}")
hdr = ["Model", "mAP50", "mAP50:95", "mAP75", "AP50 erosion", "AP50 coating", "AP50 crack", "Params (M)", "Latency (ms)", "FPS"]
lines = ["# blade_defect_det (2026-12-15 version) — val split (166 images, 353 boxes)", "",
         "COCO bbox metrics (%), input 1024, COCO-pretrained, 200 epochs, trained on train (459 images),",
         "best-on-val checkpoint evaluated on val. There is no held-out test split in this version.",
         "Params / latency from round 1 (same architectures): forward only, batch 1, 1024x1024, FP32, RTX 5070.", "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    vals = [r["mAP50"], r["mAP50_95"], r["mAP75"]] + [r[f"AP50_{c}"] for c in CLASSES]
    lines.append("| " + " | ".join([r["model"]] + [f(v) for v in vals] +
                                   [f(r["params_M"]), f(r["latency_ms"]), f(r["fps"])]) + " |")
(CODE / "results_r3.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
