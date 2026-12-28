"""Export the paired, size-reweighted seed-0 student without touching the source checkpoint."""
import hashlib, json, shutil
from pathlib import Path
from ultralytics import YOLO
import torch
from run_kd import OUT
q=OUT/'ablation_1224'/'deploy'
q.mkdir(parents=True,exist_ok=True)
src=OUT/'reweight/kd_joint_w0.3_size_s0/weights/best.pt'
ck=q/'matched.pt'
if not ck.exists():shutil.copy2(src,ck)
assert ck.read_bytes()==src.read_bytes()
torch.set_num_threads(3)
m=YOLO(str(ck),task='detect')
if not ck.with_suffix('.onnx').exists():
    p=m.export(format='onnx',opset=18,dynamic=False,simplify=True,imgsz=1024,batch=1,device='cpu')
print(m.model.model[-1].end2end)
(q/'source.json').write_text(json.dumps(dict(path=str(src),sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),seed=0,train_A3=False),indent=2))
