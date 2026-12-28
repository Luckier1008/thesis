"""Chapter 3, step 5 control: score the FP32 fine-tuned models (train_qat.py --variant FT) before and after PTQ.

For one seed and checkpoint: FP32, then fake-quantized with percentile-99.99 activations (as P2p) and with max (as P2).
Output: runs/quant/FT/check_s<seed>_<weights>.json.

Usage: python blade/ft_check.py --seed 0 --weights best
"""

import argparse
import json

import eval_kd
import ptq_modelopt as pm
import quant_eval
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--weights", choices=("best", "last"), required=True)
a = p.parse_args()
pt = pm.QOUT / "FT" / f"s{a.seed}" / "weights" / f"{a.weights}.pt"
row = {}
for mode in ("fp32", "percentile", "max"):
    y = YOLO(str(pt))
    if mode != "fp32":
        y.model = pm.calibrated(pt, a.seed, mode)
    dets, _, _ = quant_eval.predict(y, square=True)
    row[mode] = eval_kd.evaluate_dets(dets)["all"]["mAP50_95"]
(pm.QOUT / "FT" / f"check_s{a.seed}_{a.weights}.json").write_text(json.dumps(row, indent=2))
print(f"FT_s{a.seed}_{a.weights}", {k: round(v, 2) for k, v in row.items()}, flush=True)
