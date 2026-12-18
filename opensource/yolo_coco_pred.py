"""Export YOLO test-set predictions as COCO detection json, so YOLO and DETR models
are scored by the same COCOeval.

  python yolo_coco_pred.py --weights ultralytics/runs/blade/yolov8s/weights/best.pt --out <json>
"""
import argparse, json
from pathlib import Path

import sys as _sys
_sys.path = [p for p in _sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]  # code/ultralytics repo dir would shadow the package
from ultralytics import YOLO

DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--out", required=True)
p.add_argument("--imgsz", type=int, default=1024)
a = p.parse_args()

gt = json.loads((DS / "annotations/instances_test.json").read_text())
model = YOLO(a.weights)
dets = []
for im in gt["images"]:
    r = model.predict(DS / "images/test" / im["file_name"], imgsz=a.imgsz, conf=0.001, iou=0.7,
                      max_det=100, verbose=False)[0]
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        dets.append({"image_id": im["id"], "category_id": int(c),  # YOLO class idx == COCO category_id (0..2)
                     "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
Path(a.out).write_text(json.dumps(dets))
print(f"{len(dets)} detections -> {a.out}")
