"""Uniform params / latency benchmark for the blade baselines.

Measures model forward only (no pre/post-processing, no NMS), batch 1, 1024x1024,
FP32, on the local GPU, so all four models are timed the same way.

  python benchmark.py --kind yolo   --weights ultralytics/runs/blade/yolov8s/weights/best.pt
  python benchmark.py --kind rtdetr --weights <best.pth> --config <yml>
  python benchmark.py --kind dfine  --weights <best.pth> --config <yml>
Prints one JSON line: {"weights":..., "params_M":..., "latency_ms":..., "fps":...}
"""
import argparse, json, os, sys, time
from pathlib import Path

import sys as _sys
_sys.path = [p for p in _sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]  # code/ultralytics repo dir would shadow the package
import torch

CODE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["yolo", "rtdetr", "dfine"], required=True)
p.add_argument("--weights", required=True)
p.add_argument("--config")
p.add_argument("--imgsz", type=int, default=1024)
p.add_argument("--warmup", type=int, default=50)
p.add_argument("--iters", type=int, default=300)
a = p.parse_args()

if a.kind == "yolo":
    from ultralytics import YOLO
    model = YOLO(a.weights).model.float()
else:
    repo = CODE / ("RT-DETR/rtdetrv2_pytorch" if a.kind == "rtdetr" else "D-FINE")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from src.core import YAMLConfig
    cfg = YAMLConfig(a.config, resume=a.weights)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.deploy()

model = model.cuda().eval()
params = sum(t.numel() for t in model.parameters()) / 1e6
x = torch.rand(1, 3, a.imgsz, a.imgsz, device="cuda")
with torch.no_grad():
    for _ in range(a.warmup):
        model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.iters):
        model(x)
    torch.cuda.synchronize()
ms = (time.perf_counter() - t0) / a.iters * 1000
print(json.dumps({"weights": a.weights, "params_M": round(params, 2),
                  "latency_ms": round(ms, 2), "fps": round(1000 / ms, 1)}))
