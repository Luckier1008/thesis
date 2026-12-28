"""Chapter 3: per-image latency of every engine, measured back to back on an idle GPU.

Serial by design. Groups are interleaved by seed so clock and temperature drift hit all groups alike. 60 val images
preloaded in memory, after 10 warm-up passes; medians, in ms. Output: runs/quant/latency.json (read by quant_summary.py).

Usage: python blade/quant_latency.py
"""

import json
import statistics
from pathlib import Path

import coco_eval as ev
import cv2
import eval_kd
from run_kd import OUT
from ultralytics import YOLO

GROUPS = ["F0sq", "F1", "F1L1", "P1", "P2", "P2p", "Q1", "Q1p"]
Q = OUT / "quant"
images = [cv2.imread(str(ev.DS / "images/val" / im["file_name"])) for im in eval_kd.truth["images"][:60]]
result = {}
for s in range(3):
    for g in GROUPS:
        model = Path(json.loads((Q / f"{g}_s{s}" / "metrics.json").read_text())["model"])
        kw = dict(imgsz=1024, conf=0.001, iou=0.7, max_det=100, verbose=False)
        if model.suffix == ".pt":
            kw["rect"] = False
        m = YOLO(str(model), task="detect")
        speeds = [m.predict(x, **kw)[0].speed for x in images[:10] + images][10:]
        result[f"{g}_s{s}"] = dict(infer=statistics.median(v["inference"] for v in speeds),
                                   e2e=statistics.median(sum(v.values()) for v in speeds))
        del m
(Q / "latency.json").write_text(json.dumps(result, indent=2))
for g in GROUPS:
    r = [result[f"{g}_s{s}"] for s in range(3)]
    print("LAT", g, "infer", *(round(x["infer"], 2) for x in r), "e2e", *(round(x["e2e"], 2) for x in r))
