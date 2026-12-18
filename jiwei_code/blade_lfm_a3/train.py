"""Train the three-scale HS-FPN-LFM with the probability-based A3 augmentation."""
import json
from pathlib import Path

from ultralytics import YOLO
from ultralytics.nn.modules import HFP, SDP
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import intersect_dicts
from blade.crop_aug import CropTrainer

ROOT = Path(__file__).resolve().parent.parent / "ultralytics" / "runs" / "blade_r3"
DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"

# Same remapping as blade/train_r3.py.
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


if __name__ == "__main__":
    name = "yolo26s-hsfpn-lfm-a3"
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=False)
    cfg = dict(model="yolo26s-hsfpn-lfm.yaml", pretrained="yolo26s.pt", crop="scale",
               p_crop=0.5, neg=0.0, full_last=0, t_range=[8.0, 32.0],
               epochs=200, imgsz=1024, batch=8, workers=8, name=name)
    (folder / "crop_args.json").write_text(json.dumps(cfg, indent=2))
    CropTrainer.CROP = dict(mode=cfg["crop"], p_crop=cfg["p_crop"], neg=cfg["neg"], t_range=cfg["t_range"])
    CropTrainer.FULL_LAST = cfg["full_last"]
    model = YOLO(cfg["model"])
    load_remapped(model.model, cfg["pretrained"])
    model.load(model.model)
    model.train(data=DATA, epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],
                workers=cfg["workers"], trainer=CropTrainer, project=str(ROOT), name=name, exist_ok=True,
                seed=0, deterministic=False, patience=0, plots=True)
    best = ROOT / name / "weights" / "best.pt"
    m = YOLO(str(best))
    r = m.val(data=DATA, split="val", imgsz=cfg["imgsz"], batch=1, project=str(ROOT), name=f"{name}_val", exist_ok=True, plots=True)
    out = {
        "model": name,
        "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
        "per_class_AP50": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
        "per_class_AP50_95": {m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap)},
        "speed_ms": r.speed,
    }
    (ROOT / f"{name}_val" / "val_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
