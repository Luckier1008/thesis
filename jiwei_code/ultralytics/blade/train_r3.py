"""Train an Ultralytics YOLO baseline on blade_defect_det and evaluate best.pt on the val split (round 3).

Usage: python blade/train_r3.py --model yolov8s.pt [--epochs 200 --imgsz 1024 --batch 8]
       python blade/train_r3.py --model yolo26s-hsfpn.yaml --pretrained yolo26s.pt   # HS-FPN neck, remapped COCO init
"""
import argparse, json
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn.modules import HFP, SDP
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import intersect_dicts

DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"
ROOT = Path(__file__).resolve().parent.parent / "runs" / "blade_r3"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)          # yolov8s.pt / yolo26s.pt (COCO pretrained)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--imgsz", type=int, default=1024)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--name", default=None)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--pretrained", default=None)       # with a .yaml --model: COCO .pt to remap into the new layout
a = p.parse_args()
name = a.name or Path(a.model).stem


def load_remapped(model, weights):
    """Copy weights into a model whose layers were shifted by inserted HFP/SDP rows (or a P2 branch).

    Name-based loading would pair layers by index and silently load same-shaped wrong tensors, so layers are paired by
    order instead: skipping HFP/SDP, the longest prefix of layers with matching types maps source index j to index i.
    """
    src = load_checkpoint(weights)[0]
    keep = [i for i, m in enumerate(model.model) if not isinstance(m, (HFP, SDP))]
    remap = {}
    for j, (i, m) in enumerate(zip(keep, src.model)):
        if model.model[i].type != m.type:
            break
        remap[j] = i
    csd = {}
    for k, v in src.float().state_dict().items():
        _, j, rest = k.split(".", 2)
        if int(j) in remap:
            csd[f"model.{remap[int(j)]}.{rest}"] = v
    csd = intersect_dicts(csd, model.state_dict())
    model.load_state_dict(csd, strict=False)
    LOGGER.info(f"Remapped {len(csd)}/{len(model.state_dict())} items from {weights} (layers 0-{max(remap)} -> 0-{remap[max(remap)]})")


model = YOLO(a.model)
if a.pretrained:
    load_remapped(model.model, a.pretrained)
    model.load(model.model)  # sets Model.ckpt so train() seeds the trainer with these weights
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
