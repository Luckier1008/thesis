"""Chapter 3: evaluate a PyTorch, ONNX or TensorRT model on the blade val split with the chapter-2 protocol.

Predictions follow coco_eval.py (full image, imgsz 1024, conf 0.001, iou 0.7, max_det 100) and scoring reuses
eval_kd.evaluate_dets, so the numbers are directly comparable with runs/joint_sweep/runs.csv.

Usage: python blade/quant_eval.py MODEL --name F0_s0 [--half] [--ref kd_joint_w0.3_s0]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import coco_eval as ev
import eval_kd
from run_kd import OUT
from ultralytics import YOLO

QOUT = OUT / "quant"
KEYS = ["mAP50", "mAP50_95", "AP75", "AP_S", "AP_M", "AP_L", "AP_erosion", "AP_coating", "AP_crack", "R_lt8", "R_lt16"]


def predict(model, half=False, imgsz=1024, square=False):
    """Run the val images one by one and return COCO detections plus the mean per-image latency in ms.

    square=True letterboxes PyTorch inputs to the full imgsz x imgsz, as a static-shape ONNX/TensorRT model does.
    """
    m = model if isinstance(model, YOLO) else YOLO(str(model), task="detect")
    dets, times, infer = [], [], []
    for im in eval_kd.truth["images"]:
        r = m.predict(
            str(ev.DS / "images/val" / im["file_name"]),
            imgsz=imgsz,
            conf=0.001,
            iou=0.7,
            max_det=100,
            verbose=False,
            **({"quantize": 16} if half else {}),
            **({"rect": False} if square else {}),
        )[0]
        times.append(sum(r.speed.values()))
        infer.append(r.speed["inference"])
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    k = max(1, len(times) - 5)  # skip warm-up images
    return dets, sum(times[5:]) / k, sum(infer[5:]) / k


def reference(run):
    """Chapter-2 'best / all' row for a joint-sweep run, if present."""
    path = OUT / "joint_sweep" / "runs.csv"
    for row in csv.DictReader(path.open()):
        if row["run"] == run and row["stage"] == "best" and row["split"] == "all":
            return {k: float(row[k]) for k in KEYS}
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--name", required=True)
    p.add_argument("--half", action="store_true")
    p.add_argument("--square", action="store_true", help="PyTorch: full 1024x1024 letterbox like the static exports")
    p.add_argument("--ref", help="joint_sweep run to compare against, e.g. kd_joint_w0.3_s0")
    a = p.parse_args()

    folder = QOUT / a.name
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dets, latency, infer = predict(a.model, half=a.half, square=a.square)
    (folder / "coco_dets.json").write_text(json.dumps(dets))
    scores = eval_kd.evaluate_dets(dets)
    result = dict(
        name=a.name,
        model=str(Path(a.model).resolve()),
        size_mb=round(Path(a.model).stat().st_size / 2**20, 2) if Path(a.model).is_file() else None,
        latency_ms_e2e=round(latency, 2),
        latency_ms_infer=round(infer, 2),
        eval_min=round((time.time() - t0) / 60, 1),
        scores=scores,
    )
    if a.ref:
        ref = reference(a.ref)
        result["ref"] = a.ref
        result["delta_vs_ref"] = {k: round(scores["all"][k] - v, 2) for k, v in ref.items()} if ref else None
    (folder / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    s = scores["all"]
    print(
        f"{a.name}: mAP50 {s['mAP50']:.2f}  mAP50-95 {s['mAP50_95']:.2f}  AP_S {s['AP_S']:.2f}  "
        f"R<16 {s['R_lt16']:.2f}  latency {latency:.1f} ms (infer {infer:.2f} ms)",
        flush=True,
    )
    if a.ref and result["delta_vs_ref"]:
        print("delta vs", a.ref, result["delta_vs_ref"], flush=True)


if __name__ == "__main__":
    main()
