"""Load an independent best checkpoint and export raw COCO predictions and timings."""
from models import *
import os,sys,time,statistics,csv
import numpy as np,torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from torch.utils.flop_counter import FlopCounterMode
k=sys.argv[1]; out=ROOT/'runs'/k;out.mkdir(exist_ok=True)
base=ROOT.parent
gt=json.loads((DATA/'annotations/instances_val.json').read_text())
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_grad_enabled(False)
def read(i):
 with Image.open(DATA/'images/val'/i['file_name']) as f:return f.convert('RGB')
def boxpad(im):
 w,h=im.size;r=1024/max(w,h);nw,nh=round(w*r),round(h*r)
 canvas=Image.new('RGB',(1024,1024),(114,114,114));x,y=(1024-nw)//2,(1024-nh)//2
 canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(x,y))
 return canvas,x,y,nw/w,nh/h
def unpad(b,x,y,rx,ry):
 return (b-b.new_tensor([x,y,x,y]))/b.new_tensor([rx,ry,rx,ry])
meta={}
if k.startswith('yolo') and k!='yolox':
 sys.path.insert(0,str(base/'ultralytics'))
 from ultralytics import YOLO
 folder=base/'ultralytics/runs/blade_r3'/k;weights=folder/'weights/best.pt'
 detector=YOLO(str(weights))
 def predict(im):
  q=detector.predict(im,imgsz=1024,rect=False,device=0,conf=.001,iou=.7,max_det=100,verbose=False,save=False,project=str(out),name='predict',exist_ok=True)[0].boxes
  return q.xyxy,q.cls,q.conf
 predict(read(gt['images'][0]))
 model=detector.predictor.model.backend.model;raw=lambda:model(sample)
 curve=[(int(row['epoch']),float(row['metrics/mAP50-95(B)'])) for row in csv.DictReader(open(folder/'results.csv'))]
 meta['best_epoch']=max(curve,key=lambda x:x[1])[0]
 meta['training_min']=float(list(csv.DictReader(open(folder/'results.csv')))[-1]['time'])/60
elif k in ('dfine','rtdetr'):
 repo,config,tag,w=('D-FINE','dfine/custom/dfine_hgnetv2_s_blade_r3','dfine_hgnetv2_s','best_stg2.pth') if k=='dfine' else ('RT-DETR/rtdetrv2_pytorch','rtdetrv2/rtdetrv2_r18vd_blade_r3','rtdetrv2_r18vd','best.pth')
 os.chdir(base/repo);sys.path.insert(0,str(base/repo))
 from src.core import YAMLConfig
 folder=base/repo/'output/blade_r3'/tag;weights=folder/w
 cfg=YAMLConfig('configs/'+config+'.yml',resume=str(weights))
 ck=torch.load(weights,map_location='cpu',weights_only=False)
 model=cfg.model;model.load_state_dict(ck['ema']['module'] if 'ema' in ck else ck['model'])
 model=model.deploy().cuda().eval();post=cfg.postprocessor.deploy().cuda().eval()
 size=torch.tensor([[1024,1024]],device='cuda')
 def predict(im):
  a,x,y,rx,ry=boxpad(im)
  labels,boxes,scores=post(model(pil_to_tensor(a).unsqueeze(0).cuda().float()/255),size)
  return unpad(boxes[0],x,y,rx,ry),labels[0],scores[0]
 raw=lambda:model(sample)
 curve=[(row['epoch']+1,row['test_coco_eval_bbox'][0]) for row in map(json.loads,open(folder/'log.txt')) if 'test_coco_eval_bbox' in row]
 meta['best_epoch']=max(curve,key=lambda x:x[1])[0]
 meta['training_min']={'dfine':142+19/60,'rtdetr':144-5/60}[k]
else:
 from mmengine.config import Config
 from mmdet.apis import init_detector, inference_detector
 from mmdet.structures import DetDataSample
 from mmcv.transforms import Compose
 from mmengine.dataset import pseudo_collate
 import cv2
 cv2.setNumThreads(0)
 c=Config.fromfile(str(ROOT/'configs'/f'{k}.py'))
 weights=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else out/'best.pth'
 model=init_detector(c,str(weights),device='cuda:0')
 pipeline=Compose([dict(type='mmdet.LoadImageFromNDArray')]+[t for t in c.test_pipeline[1:] if t['type']!='LoadAnnotations'])
 def predict(im):
  data=pipeline(dict(img=np.ascontiguousarray(np.asarray(im)[:,:,::-1]),img_id=0))
  q=model.test_step(pseudo_collate([data]))[0].pred_instances
  return q.bboxes,q.labels,q.scores
 samples=[DetDataSample(metainfo=dict(img_shape=(1024,1024),ori_shape=(1024,1024),batch_input_shape=(1024,1024),pad_shape=(1024,1024),scale_factor=(1.,1.)))]
 def raw():return model(sample,[samples[0].clone()],mode='tensor')
 curve=[]
 if len(sys.argv)>2:out=ROOT/'build'/('probe_'+k);out.mkdir(exist_ok=True)
 else:
  hist=json.loads((out/'history.json').read_text())
  curve=[(int(i),v['ap']) for i,v in hist.items()]
  meta.update(best_epoch=max(curve,key=lambda x:x[1])[0],training_min=sum(v['seconds'] for v in hist.values())/60,peak_MiB=max(v['peak_MiB'] for v in hist.values()))
quick=len(sys.argv)>2
sample=torch.rand(1,3,1024,1024,device='cuda')
im=read(next(i for i in gt['images'] if i['width']==i['height']==1024))
predict(im); raw()
def bench(fn):
 times=[]
 for _ in range(1 if quick else 3):
  for _ in range(2 if quick else 50):fn()
  torch.cuda.synchronize();s=time.perf_counter()
  n=3 if quick else 300
  for _ in range(n):fn()
  torch.cuda.synchronize();times.append((time.perf_counter()-s)*1000/n)
 return times
def full():
 return [t.cpu() for t in predict(im)]
meta['forward_runs_ms']=bench(raw);meta['end_to_end_runs_ms']=bench(full)
meta['ms']=statistics.median(meta['forward_runs_ms']);meta['e2e_ms']=statistics.median(meta['end_to_end_runs_ms'])
meta['fps']=1000/meta['ms']
model.requires_grad_(False)
used=set()
def count(mod,args,res):
 used.update(mod.parameters(recurse=False))
hooks=[m.register_forward_hook(count) for m in model.modules()]
with FlopCounterMode(display=False) as fc:raw()
for h in hooks:h.remove()
if k=="deformable_detr":used.update(model.query_embedding.parameters())
meta.update(GFLOPs=fc.get_total_flops()/1e9,params_M=sum(p.numel() for p in used)/1e6,all_params_M=sum(p.numel() for p in model.parameters())/1e6,weights_MiB=weights.stat().st_size/2**20,weights=str(weights),torch=torch.__version__,curve=curve)
print(k,{a:b for a,b in meta.items() if a!='curve'},flush=True)
pred=[];seen=[]
for i in gt['images'][:3 if quick else None]:
 boxes,c,s=predict(read(i));seen.append(i['id'])
 for j in s.argsort(descending=True)[:100].cpu().tolist():
  score=float(s[j])
  if score<.001:continue
  a,b,x,y=boxes[j].cpu().tolist()
  a=max(0,a);b=max(0,b);x=min(i['width'],x);y=min(i['height'],y)
  if x>a and y>b:pred.append(dict(image_id=i['id'],category_id=int(c[j]),bbox=[a,b,x-a,y-b],score=score))
meta['image_ids']=seen
for name,data in [('predictions',pred),('benchmark',meta)]:
 p=out/(name+'.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(p)
print(k,len(seen),len(pred),'OK')
