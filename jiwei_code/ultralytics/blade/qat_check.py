"""Chapter 3, step 5: score QAT checkpoints as fake-quantized PyTorch models under the chapter-3 protocol.

best.pt vs the exported engine checks the export; last.pt is the fixed-epoch result, free of best-epoch selection on
val. Output: runs/quant/qat_check.json.

Usage: python blade/qat_check.py [--variants Q1 Q1p]
"""

import argparse
import json

import eval_kd
import ptq_modelopt as pm
import quant_eval
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--variants", nargs="+", default=["Q1", "Q1p"])
a = p.parse_args()
path = pm.QOUT / "qat_check.json"
rows = json.loads(path.read_text()) if path.exists() else {}
for v in a.variants:
    for s in range(3):
        engine = json.loads((pm.QOUT / f"{v}_s{s}" / "metrics.json").read_text())["scores"]["all"]["mAP50_95"]
        row = dict(engine_best=engine)
        for w in ("best", "last"):
            y = YOLO(str(pm.QOUT / v / f"s{s}" / "weights" / f"{w}.pt"))
            row["n_quantizers"] = sum(type(m).__name__ == "TensorQuantizer" and m.is_enabled for m in y.model.modules())
            dets, _, _ = quant_eval.predict(y, square=True)
            row[f"fakequant_{w}"] = eval_kd.evaluate_dets(dets)["all"]["mAP50_95"]
        rows[f"{v}_s{s}"] = row
        path.write_text(json.dumps(rows, indent=2))
        print(f"{v}_s{s}", {k: round(x, 2) for k, x in row.items()}, flush=True)
