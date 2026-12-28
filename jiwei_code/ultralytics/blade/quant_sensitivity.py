"""Chapter 3, step 4: which module groups lose accuracy under Ultralytics' INT8 QAT quantizer placement?

Calibrates the model exactly as P2 / `train(quantize=8)` does (ptq_modelopt.calibrated), then evaluates the
fake-quantized PyTorch model with one module group at a time returned to float (input and weight quantizers off). The
recovery over "all quantized" is that group's INT8 cost. Fake-quant PyTorch matches the TensorRT INT8 engines within
0.4 mAP50-95 (P2), so this ranks groups without building an engine per variant. Two global rows separate weight from
activation quantization.

Groups follow cfg/models/26/yolo26-hsfpn-lfm.yaml. Results: runs/quant/sens/s<seed>.json and a printed table.

Usage: python blade/quant_sensitivity.py --seed 0 [--groups all HFP-gate ...]
"""

import argparse
import json
import re
import time

import eval_kd
import ptq_modelopt as pm
import quant_eval
from ultralytics import YOLO


def layer(name):
    """Top-level layer index of a quantizer name like model.11.fuse.input_quantizer."""
    return int(re.match(r"model\.(\d+)\.", name).group(1))


GROUPS = {
    "backbone-P1P3": lambda n: layer(n) <= 4,  # stem convs and the two shallow C3k2 (P3 feeds HFP 18)
    "backbone-P4P5": lambda n: 5 <= layer(n) <= 9,  # incl. SPPF
    "C2PSA": lambda n: layer(n) == 10,
    "HFP-gate": lambda n: layer(n) in (11, 13, 18) and re.search(r"\.(gap|gmp|fuse|sp)\.", n) is not None,
    "HFP-out": lambda n: layer(n) in (11, 13, 18) and ".out." in n,
    "SDP": lambda n: layer(n) in (14, 19),
    "neck-topdown": lambda n: layer(n) in (16, 21),  # C3k2 after each SDP fusion (21 is the P3 output)
    "neck-bottomup": lambda n: layer(n) in (22, 24, 25),
    "neck-27": lambda n: layer(n) == 27,  # P5 output C3k2 with its PSA block
    "head": lambda n: layer(n) == 28,  # Detect stems (output convs are already float)
    # with nms=None (the default here and in chapter 2) predict and export run the one2many branches cv2/cv3 + NMS;
    # split them by task and by scale
    "head-box": lambda n: ".28.cv2." in n,
    "head-cls": lambda n: ".28.cv3." in n,
    "head-P3": lambda n: re.search(r"\.28\.cv[23]\.0\.", n) is not None,
    "head-P4": lambda n: re.search(r"\.28\.cv[23]\.1\.", n) is not None,
    "head-P5": lambda n: re.search(r"\.28\.cv[23]\.2\.", n) is not None,
    # the neck outputs P3/P4/P5 themselves: input quantizer of the first conv of each branch
    "head-in": lambda n: re.search(r"\.28\.cv(2\.\d\.0|3\.\d\.0\.0)\.conv\.input_quantizer$", n) is not None,
    "head-inner": lambda n: re.search(r"\.28\.cv[23]\.", n) is not None and n.endswith("input_quantizer")
    and re.search(r"\.28\.cv(2\.\d\.0|3\.\d\.0\.0)\.conv\.", n) is None,
    "all-weights-float": lambda n: n.endswith("weight_quantizer"),  # activations INT8 only
    "all-acts-float": lambda n: n.endswith("input_quantizer"),  # weights INT8 only
    "all-float": lambda n: True,  # sanity: must equal F0sq
}


def score(y):
    y.predictor = None  # AutoBackend deep-copies the model at predictor setup, so rebuild it to see the toggled quantizers
    dets, _, _ = quant_eval.predict(y, square=True)
    if not dets:  # a collapsed calibration (e.g. mse) can leave no box above conf 0.001
        return dict(mAP50=0.0, mAP50_95=0.0, AP_S=0.0, n_dets=0)
    return dict(eval_kd.evaluate_dets(dets)["all"], n_dets=len(dets))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--groups", nargs="*", default=list(GROUPS))
    p.add_argument("--calib", default="max", help="activation calibration: max (Ultralytics), entropy, mse, percentile")
    p.add_argument("--batches", type=int, default=8, help="calibration batches for a non-max --calib")
    p.add_argument("--pct", type=float, default=99.99, help="percentile for --calib percentile")
    a = p.parse_args()

    pt = pm.QOUT / "P2" / f"E03_s{a.seed}.pt"
    y = YOLO(str(pt))
    y.model = pm.calibrated(pt, a.seed, a.calib, a.batches, a.pct)
    quantizers = {n: q for n, q in y.model.named_modules() if type(q).__name__ == "TensorQuantizer" and q.is_enabled}

    out = pm.QOUT / "sens"
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if a.calib == "max" else f"_{a.calib}{a.pct if a.calib == 'percentile' else ''}_b{a.batches}"
    path = out / f"s{a.seed}{tag}.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    if "none" not in rows:
        rows["none"] = dict(n_off=0, **score(y))
    base = rows["none"]["mAP50_95"]
    print(f"s{a.seed}{tag} all quantized ({len(quantizers)} quantizers): mAP50-95 {base:.2f}", flush=True)

    for g in a.groups:
        off = [n for n in quantizers if GROUPS[g](n)]
        t0 = time.time()
        for n in off:
            quantizers[n].disable()
        r = score(y)
        for n in off:
            quantizers[n].enable()
        rows[g] = dict(n_off=len(off), **r)
        path.write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(f"  {g:18s} off {len(off):3d}: mAP50-95 {r['mAP50_95']:.2f} ({r['mAP50_95'] - base:+.2f})  "
              f"mAP50 {r['mAP50']:.2f}  AP_S {r['AP_S']:.2f}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
