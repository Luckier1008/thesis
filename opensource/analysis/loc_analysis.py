"""Are detection failures caused by imprecise hand-drawn boxes?

Reads analysis/preds/<model>_<split>.json (from export_preds.py) and writes to analysis/out/:
  summary.txt          all numbers quoted in the report
  ap_vs_iou.png        AP as a function of the IoU threshold (0.1 .. 0.9) per model
  iou_vs_size.png      IoU of the matched prediction vs GT size, val+test and train
  offsets.png          centre offset / size ratio of matched predictions relative to GT
  gt_status.csv        per-GT status for every model (val+test)
Run in det-dfine:  python analysis/loc_analysis.py
"""
import json, contextlib, io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from faster_coco_eval import COCO, COCOeval_faster

CODE = Path(__file__).resolve().parents[1]
DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
ANN = {"valtest": CODE / "data/blade_valtest/instances_valtest.json", "train": DS / "annotations/instances_train.json"}
MODELS = {"yolov8s": "YOLOv8s", "yolo26s": "YOLO26s", "rtdetr": "RT-DETRv2-S", "dfine": "D-FINE-S"}
CLS = ["erosion", "coating", "crack"]
OUT = CODE / "analysis/out"; OUT.mkdir(exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)


def iou_mat(a, b):  # xywh -> IoU matrix
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1) - inter + 1e-9)


def coco_ap(gt_path, dets, thrs):
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(str(gt_path)); d = g.loadRes(dets)
        E = COCOeval_faster(g, d, "bbox"); E.params.iouThrs = np.array(thrs); E.evaluate(); E.accumulate()
    pr = E.eval["precision"][:, :, :, 0, -1]  # T,R,K  (area all, maxDet 100)
    return np.array([pr[t][pr[t] > -1].mean() for t in range(len(thrs))])


def oper_thr(gt, dets):
    """Score threshold maximising F1 at IoU 0.5 (greedy per-class matching)."""
    best = (0, 0.5)
    for t in np.arange(0.05, 0.95, 0.01):
        tp = fp = 0
        for (iid, c), gb in gt["by"].items():
            pb = [d for d in dets.get((iid, c), []) if d[1] >= t]
            if not pb: continue
            m = iou_mat([p[0] for p in pb], gb); used = set()
            for i in np.argsort([-p[1] for p in pb]):
                j = int(m[i].argmax()) if len(gb) else -1
                if j >= 0 and m[i, j] >= 0.5 and j not in used: used.add(j); tp += 1
                else: fp += 1
        for (iid, c), pb in dets.items():
            if (iid, c) not in gt["by"]: fp += sum(p[1] >= t for p in pb)
        f1 = 2 * tp / (2 * tp + fp + (gt["n"] - tp))
        if f1 > best[0]: best = (f1, t)
    return best[1]


def load(split):
    g = json.loads(ANN[split].read_text())
    ims = {i["id"]: i for i in g["images"]}
    by = {}
    for a in g["annotations"]: by.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    return {"g": g, "ims": ims, "by": by, "n": len(g["annotations"])}


def preds(m, split):
    d = {}
    for x in json.loads((CODE / f"analysis/preds/{m}_{split}.json").read_text()):
        d.setdefault((x["image_id"], x["category_id"]), []).append((x["bbox"], x["score"]))
    return d


def match_gt(gt, dets, thr):
    """For every GT: best IoU among same-class predictions with score>=thr, and that box."""
    rows = []
    for a in gt["g"]["annotations"]:
        im = gt["ims"][a["image_id"]]; s = 1024 / max(im["width"], im["height"])  # px in the 1024 network input
        pb = [p for p in dets.get((a["image_id"], a["category_id"]), []) if p[1] >= thr]
        if pb:
            m = iou_mat(a["bbox"], [p[0] for p in pb])[0]; k = int(m.argmax()); iou, box, sc = m[k], pb[k][0], pb[k][1]
        else:
            iou, box, sc = 0.0, None, 0.0
        poly = np.array(a["segmentation"][0]).reshape(-1, 2)
        obb_area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
        rows.append(dict(id=a["id"], img=a["image_id"], cls=a["category_id"], gt=a["bbox"], pred=box, iou=iou, score=sc,
                         side=min(a["bbox"][2:]) * s, scale=s, fill=obb_area / (a["bbox"][2] * a["bbox"][3])))
    return rows


thrs = [round(x, 2) for x in np.arange(0.1, 0.951, 0.05)]
GT = {s: load(s) for s in ANN}
say("== Box sizes (short side, px in the 1024 network input)")
for s in ANN:
    side = np.array([r["side"] for r in match_gt(GT[s], {}, 1)])
    say(f"  {s}: median {np.median(side):.1f}, <10px {np.mean(side < 10):.0%}, <16px {np.mean(side < 16):.0%}, <32px {np.mean(side < 32):.0%}")

say("\n== IoU sensitivity: share of val+test GT boxes whose IoU with themselves drops below 0.5 when shifted by k px (1024 input) in x and y")
rows0 = match_gt(GT["valtest"], {}, 1)
for k in [1, 2, 3, 4, 6]:
    ious = []
    for r in rows0:
        w, h = r["gt"][2] * r["scale"], r["gt"][3] * r["scale"]
        ious.append(iou_mat([0, 0, w, h], [k, k, w, h])[0, 0])
    ious = np.array(ious)
    say(f"  shift {k}px: median IoU {np.median(ious):.2f}, below 0.5: {np.mean(ious < 0.5):.0%}")

res = {}
plt.figure(figsize=(6.5, 4.2))
for m, name in MODELS.items():
    res[m] = {}
    for s in ANN:
        dets_list = json.loads((CODE / f"analysis/preds/{m}_{s}.json").read_text())
        ap = coco_ap(ANN[s], dets_list, thrs)
        d = preds(m, s); t = oper_thr(GT[s], d); rows = match_gt(GT[s], d, t)
        res[m][s] = dict(ap=ap, thr=t, rows=rows)
    plt.plot(thrs, res[m]["valtest"]["ap"] * 100, "o-", ms=3, label=name)
plt.xlabel("IoU threshold"); plt.ylabel("mAP (%)"); plt.title("val+test: mAP vs IoU threshold (epoch 200)")
plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(OUT / "ap_vs_iou.png", dpi=150); plt.close()

say("\n== mAP vs IoU threshold (val+test, epoch-200 weights) — check: AP@0.5 equals the epoch-200 CSV value")
say("  model         " + " ".join(f"{t:>5}" for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]) + "   | train AP@0.1 / @0.5")
for m, name in MODELS.items():
    ap = dict(zip(thrs, res[m]["valtest"]["ap"])); apt = dict(zip(thrs, res[m]["train"]["ap"]))
    say(f"  {name:12s}  " + " ".join(f"{ap[t] * 100:5.1f}" for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75])
        + f"   | {apt[0.1] * 100:5.1f} / {apt[0.5] * 100:5.1f}")

say("\n== GT status at each model's max-F1 score threshold: hit (IoU>=0.5) / loc-error (0.1<=IoU<0.5) / miss (IoU<0.1)")
for s in ["valtest", "train"]:
    say(f"  [{s}]")
    for m, name in MODELS.items():
        r = res[m][s]; iou = np.array([x["iou"] for x in r["rows"]])
        hit, loc, miss = np.mean(iou >= .5), np.mean((iou >= .1) & (iou < .5)), np.mean(iou < .1)
        say(f"    {name:12s} thr {r['thr']:.2f}: hit {hit:5.1%}  loc-error {loc:5.1%}  miss {miss:5.1%}  "
            f"(of the non-hits, {loc / (loc + miss + 1e-9):.0%} are loc-errors)")

# per-GT table + consensus between models
vt = {m: {x["id"]: x for x in res[m]["valtest"]["rows"]} for m in MODELS}
ids = [a["id"] for a in GT["valtest"]["g"]["annotations"]]
with open(OUT / "gt_status.csv", "w") as f:
    f.write("gt_id,image,cls,short_side_px1024,obb_fill," + ",".join(f"iou_{m}" for m in MODELS) + ",n_models_loc_err,consensus_iou_models,consensus_iou_gt\n")
    cons = []
    for i in ids:
        r0 = vt["dfine"][i]; ious = [vt[m][i]["iou"] for m in MODELS]
        boxes = [vt[m][i]["pred"] for m in MODELS if vt[m][i]["pred"] is not None and vt[m][i]["iou"] >= .1]
        nle = sum(.1 <= x < .5 for x in ious)
        if len(boxes) >= 3:
            b = np.array(boxes); x1, y1 = b[:, 0], b[:, 1]; x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
            c = [np.median(x1), np.median(y1), np.median(x2) - np.median(x1), np.median(y2) - np.median(y1)]
            ciou_m = float(np.mean(iou_mat(c, b))); ciou_g = float(iou_mat(c, r0["gt"])[0, 0])
            cons.append((i, nle, ciou_m, ciou_g, r0["side"], r0["cls"]))
        else:
            ciou_m = ciou_g = float("nan")
        f.write(f"{i},{GT['valtest']['ims'][r0['img']]['file_name']},{CLS[r0['cls']]},{r0['side']:.1f},{r0['fill']:.2f},"
                + ",".join(f"{x:.3f}" for x in ious) + f",{nle},{ciou_m:.3f},{ciou_g:.3f}\n")
cons = np.array(cons)
say("\n== Do the models agree with each other more than with the label? (val+test GT boxes found by >=3 models, IoU>=0.1)")
say("   consensus = median box of those models; 'models' = mean IoU of each model's box with the consensus")
for name, sel in [("all", np.ones(len(cons), bool)), ("GT where >=2 models have a loc-error", cons[:, 1] >= 2)]:
    c = cons[sel]
    say(f"  {name}: n={len(c)}  IoU(consensus, models) median {np.median(c[:, 2]):.2f}  IoU(consensus, label) median {np.median(c[:, 3]):.2f}"
        f"  ; label IoU<0.5 while models agree (>=0.7): {int(np.sum((c[:, 3] < .5) & (c[:, 2] >= .7)))}")

say("\n== Localisation residuals of matched predictions (IoU>=0.1, D-FINE-S and YOLOv8s), relative to GT size")
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
for row, m in enumerate(["dfine", "yolov8s"]):
    for s, col in [("valtest", "C3"), ("train", "C0")]:
        r = [x for x in res[m][s]["rows"] if x["iou"] >= .1]
        g = np.array([x["gt"] for x in r]); p = np.array([x["pred"] for x in r])
        dx = (p[:, 0] + p[:, 2] / 2 - g[:, 0] - g[:, 2] / 2) / g[:, 2]; dy = (p[:, 1] + p[:, 3] / 2 - g[:, 1] - g[:, 3] / 2) / g[:, 3]
        lw, lh = np.log2(p[:, 2] / g[:, 2]), np.log2(p[:, 3] / g[:, 3])
        side = np.array([x["side"] for x in r]); iou = np.array([x["iou"] for x in r])
        say(f"  {MODELS[m]:10s} {s:7s} n={len(r)}: centre dx/w mean {dx.mean():+.3f} (|.| med {np.median(abs(dx)):.3f}), dy/h mean {dy.mean():+.3f}"
            f" (|.| med {np.median(abs(dy)):.3f}); size ratio w {2 ** np.median(lw):.2f}, h {2 ** np.median(lh):.2f}; median IoU {np.median(iou):.2f}")
        ax[row, 0].scatter(dx, dy, s=10, alpha=.6, c=col, label=s)
        ax[row, 1].scatter(lw, lh, s=10, alpha=.6, c=col, label=s)
        ax[row, 2].scatter(side, iou, s=10, alpha=.6, c=col, label=s)
    ax[row, 0].set(xlabel="centre offset dx / GT w", ylabel="dy / GT h", title=f"{MODELS[m]}: centre offset", xlim=(-1, 1), ylim=(-1, 1))
    ax[row, 1].set(xlabel="log2(pred w / GT w)", ylabel="log2(pred h / GT h)", title=f"{MODELS[m]}: size ratio", xlim=(-2, 2), ylim=(-2, 2))
    ax[row, 2].set(xscale="log", xlabel="GT short side (px, 1024 input)", ylabel="IoU", title=f"{MODELS[m]}: IoU vs size")
    ax[row, 2].axhline(.5, ls="--", c="k", lw=.8)
    for a_ in ax[row, :2]: a_.axhline(0, c="k", lw=.5); a_.axvline(0, c="k", lw=.5)
    for a_ in ax[row]: a_.grid(alpha=.3); a_.legend()
plt.tight_layout(); plt.savefig(OUT / "offsets.png", dpi=150); plt.close()

say("\n== IoU of matched predictions by GT size bucket (val+test | train), all 4 models pooled; share with IoU<0.5")
for lo, hi in [(0, 10), (10, 16), (16, 32), (32, 1e9)]:
    out = []
    for s in ["valtest", "train"]:
        iou = np.array([x["iou"] for m in MODELS for x in res[m][s]["rows"] if lo <= x["side"] < hi and x["iou"] >= .1])
        out.append(f"n={len(iou):3d} med {np.median(iou):.2f} <0.5 {np.mean(iou < .5):4.0%}" if len(iou) else "n=0")
    say(f"  short side {lo:>3}-{hi if hi < 1e9 else 'inf':>3}px: {out[0]}  |  {out[1]}")

say("\n== Loose boxes from rotated labels: OBB area / HBB area ('fill') vs IoU (val+test, 4 models pooled, matched)")
for lo, hi in [(0, .5), (.5, .8), (.8, 1.01)]:
    iou = np.array([x["iou"] for m in MODELS for x in res[m]["valtest"]["rows"] if lo <= x["fill"] < hi and x["iou"] >= .1])
    say(f"  fill {lo:.1f}-{min(hi, 1):.1f}: n={len(iou)} median IoU {np.median(iou) if len(iou) else float('nan'):.2f}")

json.dump({m: {s: [dict(id=x["id"], iou=float(x["iou"]), pred=x["pred"], score=x["score"]) for x in res[m][s]["rows"]]
               for s in ANN} | {"thr": {s: res[m][s]["thr"] for s in ANN}} for m in MODELS},
          open(OUT / "matches.json", "w"))
(OUT / "summary.txt").write_text("\n".join(log) + "\n")
