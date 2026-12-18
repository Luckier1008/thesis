"""Round 2: per-epoch metrics of the 4 baselines on merged val+test (70 images, 113 boxes).

Every model saved the full COCOeval `eval` dict for every epoch (eval/<epoch>.pth); all metrics
below are computed from those arrays with the same formulas, so the four models are comparable.

  python plot_valtest.py      (det-dfine env: torch + matplotlib)  ->  code/figures/valtest/{<model>.png, compare.png, <model>_metrics.csv}
Safe to run while training is still going: it plots the epochs available so far.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CODE = Path(__file__).resolve().parent
OUT = CODE / "figures/valtest"
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
SHORT = ["erosion", "coating", "crack"]
MODELS = [  # name, eval dir, offset added to the file's epoch number to make it 1-based
    ("YOLOv8s", CODE / "ultralytics/runs/blade_vt/yolov8s/eval", 0),
    ("YOLO26s", CODE / "ultralytics/runs/blade_vt/yolo26s/eval", 0),
    ("RT-DETRv2-S", CODE / "RT-DETR/rtdetrv2_pytorch/output/blade_vt/rtdetrv2_r18vd/eval", 1),
    ("D-FINE-S", CODE / "D-FINE/output/blade_vt/dfine_hgnetv2_s/eval", 1),
]
COLORS = ["#2a6fdb", "#e07b39", "#2e9e5b", "#b5446e"]


def mean_valid(x):
    x = x[x > -1]
    return float(x.mean()) if x.size else float("nan")


def metrics(ev):
    """COCO metrics from an `eval` dict. precision: [T=10 IoU, R=101, K, A=4 area, M=3 maxDets]."""
    if "precision" not in ev:  # epoch with no detections at all
        return None
    P = np.asarray(ev["precision"])
    R = np.asarray(ev["recall"])  # [T, K, A, M]
    m = {
        "mAP50_95": mean_valid(P[:, :, :, 0, -1]),
        "mAP50": mean_valid(P[0, :, :, 0, -1]),
        "mAP75": mean_valid(P[5, :, :, 0, -1]),
        "AP_small": mean_valid(P[:, :, :, 1, -1]),
        "AP_medium": mean_valid(P[:, :, :, 2, -1]),
        "AP_large": mean_valid(P[:, :, :, 3, -1]),
        "AR100": mean_valid(R[:, :, 0, -1]),
    }
    for k, c in enumerate(SHORT):
        m[f"AP50_{c}"] = mean_valid(P[0, :, k, 0, -1])
        m[f"AP50_95_{c}"] = mean_valid(P[:, :, k, 0, -1])
    # Precision / Recall at the max-F1 point of the class-averaged PR curve, IoU = 0.5
    rec = np.linspace(0, 1, 101)
    prec = np.clip(P[0, :, :, 0, -1], 0, None).mean(axis=1)  # -1 (unreachable recall) -> 0
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(f1.argmax())
    m.update(P_at_maxF1=float(prec[i]), R_at_maxF1=float(rec[i]), F1=float(f1[i]))
    return m


def load(eval_dir, offset):
    rows = []
    for f in sorted(eval_dir.glob("[0-9]*.pth")):
        m = metrics(torch.load(f, map_location="cpu", weights_only=False))
        if m:
            rows.append({"epoch": int(f.stem) + offset, **m})
    return sorted(rows, key=lambda r: r["epoch"])


def line(ax, rows, key, **kw):
    ax.plot([r["epoch"] for r in rows], [100 * r[key] for r in rows], **kw)


OUT.mkdir(parents=True, exist_ok=True)
data = []
for (name, d, off), color in zip(MODELS, COLORS):
    rows = load(d, off) if d.exists() else []
    if not rows:
        print(f"[skip] {name}: no eval files yet"); continue
    data.append((name, color, rows))
    with open(OUT / f"{name}_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    # ---- per-model figure ----
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    panels = [
        ("mAP", [("mAP50", "mAP50"), ("mAP50_95", "mAP50:95"), ("mAP75", "mAP75")]),
        ("Precision / Recall / F1 (IoU 0.5, max-F1 point)", [("P_at_maxF1", "Precision"), ("R_at_maxF1", "Recall"), ("F1", "F1")]),
        ("Recall (AR@100, IoU 0.5:0.95)", [("AR100", "AR@100")]),
        ("AP50 per class", [(f"AP50_{c}", c) for c in SHORT]),
        ("AP50:95 per class", [(f"AP50_95_{c}", c) for c in SHORT]),
        ("AP50:95 by object size", [("AP_small", "small"), ("AP_medium", "medium"), ("AP_large", "large")]),
    ]
    best = max(rows, key=lambda r: r["mAP50_95"])
    for a, (title, keys) in zip(ax.flat, panels):
        for key, label in keys:
            line(a, rows, key, label=label, lw=1.2)
        a.set_title(title); a.set_xlabel("epoch"); a.set_ylabel("%"); a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=8)
    ax[0, 0].axvline(best["epoch"], color="gray", ls=":", lw=1)
    fig.suptitle(f"{name} on merged val+test (70 img, 113 boxes) — {rows[-1]['epoch']} epochs; "
                 f"best mAP50:95 {100 * best['mAP50_95']:.1f} (mAP50 {100 * best['mAP50']:.1f}) @ep{best['epoch']}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=140)
    plt.close(fig)
    print(f"{name}: {len(rows)} epochs, best mAP50:95 {100 * best['mAP50_95']:.1f} @ep{best['epoch']}, "
          f"last mAP50 {100 * rows[-1]['mAP50']:.1f} mAP50:95 {100 * rows[-1]['mAP50_95']:.1f}")

# ---- comparison figure ----
if data:
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for a, (key, title) in zip(ax.flat, [("mAP50", "mAP50"), ("mAP50_95", "mAP50:95"), ("mAP75", "mAP75"),
                                         ("P_at_maxF1", "Precision (max-F1, IoU 0.5)"),
                                         ("R_at_maxF1", "Recall (max-F1, IoU 0.5)"), ("F1", "F1 (IoU 0.5)")]):
        for name, color, rows in data:
            line(a, rows, key, color=color, label=name, lw=1.2)
        a.set_title(title); a.set_xlabel("epoch"); a.set_ylabel("%"); a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=8)
    fig.suptitle("Merged val+test (70 images, 113 boxes): per-epoch COCO metrics, all models", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=140)
    plt.close(fig)
print(OUT)
