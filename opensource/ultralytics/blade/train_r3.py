"""Train an Ultralytics YOLO baseline on blade_defect_det and evaluate best.pt on the val split (round 3).

Usage: python blade/train_r3.py --model yolov8s.pt [--epochs 200 --imgsz 1024 --batch 8]
"""
import argparse, json
from pathlib import Path
from ultralytics import YOLO

DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"
ROOT = Path(__file__).resolve().parent.parent / "runs" / "blade_r3"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)          # yolov8s.pt / yolo26s.pt (COCO pretrained)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--imgsz", type=int, default=1024)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--name", default=None)
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
name = a.name or Path(a.model).stem

model = YOLO(a.model)
model.train(data=DATA, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
            project=str(ROOT), name=name, exist_ok=True, seed=0, deterministic=False,
            patience=0, plots=True)

best = ROOT / name / "weights" / "best.pt"
m = YOLO(str(best))
r = m.val(data=DATA, split="val", imgsz=a.imgsz, batch=1, project=str(ROOT), name=f"{name}_val", exist_ok=True, plots=True)
out = {
    "model": name,
    "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
    "per_class_AP50": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
    "per_class_AP50_95": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap)},
    "speed_ms": r.speed,
}
(ROOT / f"{name}_val" / "val_metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
