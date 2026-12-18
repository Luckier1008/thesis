"""Train YOLO26s on blade_defect_det with online defect scale-aware cropping (experiments A0-A5), then validate best.pt.

Same settings and final validation as train_r3.py; only the train-set sampling changes.
  A0 --crop none --name crop_a0
  A1 --crop fixed --name crop_a1
  A2 --crop random --name crop_a2
  A3 --crop scale --name crop_a3
  A4 --crop scale --neg 0.1 --name crop_a4
  A5 --crop scale --neg 0.1 --full-last 20 --name crop_a5
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_aug import CropTrainer  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"
ROOT = Path(__file__).resolve().parent.parent / "runs" / "blade_r3"

p = argparse.ArgumentParser()
p.add_argument("--model", default="yolo26s.pt")
p.add_argument("--crop", choices=["none", "fixed", "random", "scale"], default="none")
p.add_argument("--p-crop", type=float, default=0.5)   # share of image loads replaced by a crop
p.add_argument("--neg", type=float, default=0.0)      # share of crops that are defect-free windows
p.add_argument("--full-last", type=int, default=0)    # final epochs trained on full images only
p.add_argument("--t-range", type=float, nargs=2, default=[8.0, 32.0])  # scale mode: target short side in input px
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--imgsz", type=int, default=1024)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--name", required=True)
a = p.parse_args()

CropTrainer.CROP = {"mode": a.crop, "p_crop": a.p_crop, "neg": a.neg, "t_range": a.t_range}
CropTrainer.FULL_LAST = a.full_last
model = YOLO(a.model)
model.train(data=DATA, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, trainer=CropTrainer,
            project=str(ROOT), name=a.name, exist_ok=True, seed=0, deterministic=False, patience=0, plots=True)
(ROOT / a.name / "crop_args.json").write_text(json.dumps(vars(a), indent=2))

best = ROOT / a.name / "weights" / "best.pt"
m = YOLO(str(best))
r = m.val(data=DATA, split="val", imgsz=a.imgsz, batch=1, project=str(ROOT), name=f"{a.name}_val", exist_ok=True, plots=True)
out = {
    "model": a.name,
    "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
    "per_class_AP50": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
    "per_class_AP50_95": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap)},
    "speed_ms": r.speed,
}
(ROOT / f"{a.name}_val" / "val_metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
