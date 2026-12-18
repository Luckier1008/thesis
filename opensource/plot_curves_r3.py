"""Plot training loss and val accuracy curves of the round-3 blade baselines (2026-12-15 dataset, val = 166 images).

  python plot_curves_r3.py            -> code/figures/training_curves_r3.png
Reads ultralytics/runs/blade_r3/<m>/results.csv (YOLO) and output/blade_r3/<m>/log.txt (RT-DETR, D-FINE).
Re-run any time; models that have not started yet are skipped.
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parent
RUNS = [
    ("D-FINE-S", "detr", CODE / "D-FINE/output/blade_r3/dfine_hgnetv2_s/log.txt"),
    ("RT-DETRv2-S", "detr", CODE / "RT-DETR/rtdetrv2_pytorch/output/blade_r3/rtdetrv2_r18vd/log.txt"),
    ("YOLOv8s", "yolo", CODE / "ultralytics/runs/blade_r3/yolov8s/results.csv"),
    ("YOLO26s", "yolo", CODE / "ultralytics/runs/blade_r3/yolo26s/results.csv"),
]
COLORS = ["#b5446e", "#2e9e5b", "#2a6fdb", "#e07b39"]  # same colour per model as round 1


def load(kind, path):
    """-> dict(epoch=[], loss={name: []}, map50=[], map=[])"""
    d = {"epoch": [], "loss": {}, "map50": [], "map": []}
    if kind == "yolo":
        for r in csv.DictReader(open(path)):
            r = {k.strip(): v for k, v in r.items()}
            d["epoch"].append(int(r["epoch"]))
            for k in r:  # YOLO26 has no dfl_loss, so take whatever loss columns exist
                if k.endswith("_loss"):
                    d["loss"].setdefault(k, []).append(float(r[k]))
            d["map50"].append(float(r["metrics/mAP50(B)"]))
            d["map"].append(float(r["metrics/mAP50-95(B)"]))
    else:
        for line in open(path):
            r = json.loads(line)
            d["epoch"].append(int(r["epoch"]) + 1)
            d["loss"].setdefault("train/loss", []).append(float(r["train_loss"]))
            ap = r.get("test_coco_eval_bbox", [float("nan")] * 2)
            d["map"].append(ap[0]); d["map50"].append(ap[1])
    return d


data = [(n, c, load(k, p)) for (n, k, p), c in zip(RUNS, COLORS) if p.exists() and p.stat().st_size]
if not data:
    raise SystemExit("no training logs yet")

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
(a_loss, a_val), (a50, a5095) = ax

for name, c, d in data:
    e = d["epoch"]
    if "train/loss" in d["loss"]:  # DETR: one total loss
        a_loss.plot(e, d["loss"]["train/loss"], color=c, label=f"{name} train total")
    else:
        styles = ["-", "--", ":", "-."]
        for split, axis in (("train", a_loss), ("val", a_val)):
            for k, ls in zip([k for k in d["loss"] if k.startswith(split + "/")], styles):
                axis.plot(e, d["loss"][k], color=c, ls=ls, label=f"{name} {k.split('/')[1]}")
    a50.plot(e, [100 * v for v in d["map50"]], color=c, label=name)
    a5095.plot(e, [100 * v for v in d["map"]], color=c, label=name)
    i = max(range(len(e)), key=lambda j: d["map50"][j])
    a50.annotate(f"best {100 * d['map50'][i]:.1f} @ep{e[i]}", (e[i], 100 * d["map50"][i]),
                 xytext=(4, 6), textcoords="offset points", fontsize=8, color=c)

a_loss.set_title("Train loss")
a_val.set_title("Val loss (YOLO only; DETR repos log no val loss)")
a50.set_title("Val mAP@0.5 (%)")
a5095.set_title("Val mAP@0.5:0.95 (%)")
for a in ax.flat:
    a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=7, ncol=2)
    a.spines[["top", "right"]].set_visible(False)
done = ", ".join(f"{n} {d['epoch'][-1]} ep" for n, _, d in data)
fig.suptitle(f"blade_defect_det round 3 training curves  ({done})", fontsize=12)
fig.tight_layout()
out = CODE / "figures/training_curves_r3.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(out)
