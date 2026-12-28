"""Evaluate the frozen RT-DETRv2 teacher with exactly the student protocol of eval_kd.py (same GT, metrics, FP budget)."""

import json

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

import coco_eval as ev
from eval_kd import evaluate_dets, truth
from run_kd import OUT
from train_kd import CFG, DS, TEACHER

DEST = OUT / "teacher_eval"


def build():
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(CFG), resume=str(TEACHER))
    ck = torch.load(TEACHER, map_location="cpu", weights_only=True)
    ema = (ck.get("ema") or {}).get("module")
    model = cfg.model
    model.load_state_dict(ema if ema is not None else ck["model"], strict=True)
    return model.deploy().eval().cuda(), cfg.postprocessor.deploy().eval().cuda()


@torch.no_grad()
def main():
    DEST.mkdir(exist_ok=True)
    model, post = build()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.zeros(1, 3, 1024, 1024, device="cuda")
    with FlopCounterMode(display=False) as fc:
        model(x)
    gflops = fc.get_total_flops() / 1e9
    dets = []
    for im in truth["images"]:
        img = Image.open(DS / "images/val" / im["file_name"]).convert("RGB")
        w, h = img.size
        assert (w, h) == (im["width"], im["height"])
        x = TF.to_tensor(TF.resize(img, [1024, 1024])).unsqueeze(0).cuda()  # same Resize + [0,1] as the teacher val loader
        labels, boxes, scores = post(model(x), torch.tensor([[w, h]], device="cuda"))
        keep = scores[0].argsort(descending=True)[:100]  # max_det 100, as for the students
        for c, (x1, y1, x2, y2), s in zip(labels[0][keep].tolist(), boxes[0][keep].tolist(), scores[0][keep].tolist()):
            if s >= 0.001:
                dets.append({"image_id": im["id"], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    (DEST / "coco_dets.json").write_text(json.dumps(dets))
    scores = evaluate_dets(dets)
    rows = [dict(run="teacher", group="Teacher", stage="best", split=k, params_M=params, GFLOPs=gflops, **v) for k, v in scores.items()]
    (DEST / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(f"params {params:.2f} M, {gflops:.1f} GFLOPs @1024")
    print(json.dumps(scores["all"], indent=1))


if __name__ == "__main__":
    main()
