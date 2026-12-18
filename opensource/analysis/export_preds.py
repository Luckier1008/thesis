"""Export COCO-format detections of one trained model on the merged val+test set or the train set.

  python analysis/export_preds.py --kind yolo   --weights <last.pt>  --split valtest --out <json>
  python analysis/export_preds.py --kind rtdetr --weights <last.pth> --config <yml> --split train --out <json>
Uses each model's own eval preprocessing (YOLO letterbox / DETR resize to 1024x1024), conf 0.001, top 100 per image.
"""
import argparse, json, os, sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (CODE, CODE / "analysis")]
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
ANN = {"valtest": (CODE / "data/blade_valtest/instances_valtest.json", DS / "images"),
       "train": (DS / "annotations/instances_train.json", DS / "images/train")}

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["yolo", "rtdetr", "dfine"], required=True)
p.add_argument("--weights", required=True)
p.add_argument("--config")
p.add_argument("--split", choices=list(ANN), required=True)
p.add_argument("--out", required=True)
p.add_argument("--imgsz", type=int, default=1024)
a = p.parse_args()
weights, out = Path(a.weights).resolve(), Path(a.out).resolve()
ann, root = ANN[a.split]
gt = json.loads(ann.read_text())
dets = []

if a.kind == "yolo":
    from ultralytics import YOLO
    model = YOLO(str(weights))
    for im in gt["images"]:
        r = model.predict(str(root / im["file_name"]), imgsz=a.imgsz, conf=0.001, iou=0.7, max_det=100, verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
else:
    import torchvision.transforms.functional as F
    repo = CODE / ("RT-DETR/rtdetrv2_pytorch" if a.kind == "rtdetr" else "D-FINE")
    cfgp = Path(a.config).resolve()
    sys.path.insert(0, str(repo)); os.chdir(repo)
    from src.core import YAMLConfig
    cfg = YAMLConfig(str(cfgp), resume=str(weights))
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"])
    model, post = cfg.model.deploy().cuda().eval(), cfg.postprocessor.deploy().cuda().eval()
    with torch.no_grad():
        for im in gt["images"]:
            pil = Image.open(root / im["file_name"]).convert("RGB")
            x = F.to_tensor(pil.resize((a.imgsz, a.imgsz), Image.BILINEAR))[None].cuda()
            labels, boxes, scores = post(model(x), torch.tensor([[pil.width, pil.height]]).cuda())
            k = scores[0].argsort(descending=True)[:100]
            for c, (x1, y1, x2, y2), s in zip(labels[0][k].tolist(), boxes[0][k].tolist(), scores[0][k].tolist()):
                if s >= 0.001:
                    dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})

out.write_text(json.dumps(dets))
print(f"{len(dets)} detections -> {out}")
