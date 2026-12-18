"""Round 2: train a YOLO baseline on blade_defect_det train split and, after EVERY epoch,
score that epoch's weights (last.pt = EMA weights) on the merged val+test set with COCOeval.

Saves the COCOeval `eval` dict per epoch to runs/blade_vt/<name>/eval/<epoch>.pth so all
four models' curves are computed the same way (see code/plot_valtest.py).

Usage: python blade/train_valtest.py --model yolov8s.pt [--epochs 200 --imgsz 1024 --batch 8]
"""
import argparse
from pathlib import Path

import torch
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

CODE = Path(__file__).resolve().parents[2]
DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
DATA = CODE / "data/blade_valtest/data_valtest.yaml"
GT_JSON = CODE / "data/blade_valtest/instances_valtest.json"
ROOT = CODE / "ultralytics/runs/blade_vt"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)          # yolov8s.pt / yolo26s.pt (COCO pretrained)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--imgsz", type=int, default=1024)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--name", default=None)
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
name = a.name or Path(a.model).stem
EVAL_DIR = ROOT / name / "eval"

gt = COCO(str(GT_JSON))
images = gt.dataset["images"]
paths = [str(DS / "images" / im["file_name"]) for im in images]


def coco_eval_epoch(trainer):
    """on_fit_epoch_end runs after save_model(), so last.pt holds this epoch's EMA weights."""
    epoch = trainer.epoch + 1
    if epoch > trainer.epochs:  # extra call after the final best.pt validation, not a new epoch
        return
    m = YOLO(str(trainer.last))
    dets = []
    for im, r in zip(images, m.predict(paths, imgsz=a.imgsz, conf=0.001, iou=0.7, max_det=100,
                                       batch=8, verbose=False, stream=True)):
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c),  # class idx == category_id (0..2)
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if not dets:  # very early epochs may predict nothing
        torch.save({"empty": True}, EVAL_DIR / f"{epoch:03}.pth")
        return
    e = COCOeval_faster(gt, gt.loadRes(dets), "bbox", print_function=lambda *x: None)
    e.evaluate(); e.accumulate(); e.summarize()
    torch.save(e.eval, EVAL_DIR / f"{epoch:03}.pth")
    print(f"[valtest COCO] epoch {epoch}: mAP50:95 {e.stats[0]:.4f}  mAP50 {e.stats[1]:.4f}")
    del m
    torch.cuda.empty_cache()


model = YOLO(a.model)
model.add_callback("on_fit_epoch_end", coco_eval_epoch)
model.train(data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
            project=str(ROOT), name=name, exist_ok=True, seed=0, deterministic=False,
            patience=0, plots=True, save_period=10)
