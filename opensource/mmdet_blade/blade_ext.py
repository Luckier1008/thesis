from models import *
import numpy as np,torch,time
from mmdet.registry import TRANSFORMS,HOOKS,METRICS
from mmengine.hooks import Hook
from mmengine.evaluator import BaseMetric
from faster_coco_eval import COCO,COCOeval_faster
from mmcv.transforms import LoadImageFromFile
@TRANSFORMS.register_module()
class BladeLoad(LoadImageFromFile):
 def transform(self,r):
  cache=ROOT/'build/pixels'/(Path(r['img_path']).name+'.npy')
  if not cache.exists():return super().transform(r)
  a=np.load(cache,mmap_mode='c')
  r.update(img=a,ori_shape=a.shape[:2],img_shape=a.shape[:2])
  return r
@METRICS.register_module()
class BladeMetric(BaseMetric):
 default_prefix='blade'
 def process(self,data_batch,data_samples):
  for s in data_samples:
   p=s['pred_instances'];b=p['bboxes'].detach().cpu().tolist();l=p['labels'].tolist();scores=p['scores'].tolist()
   dets=[]
   for j in sorted(range(len(scores)),key=lambda j:-scores[j])[:100]:
    x,y,a,d=b[j]
    if scores[j]>=.001 and a>x and d>y:
     dets.append(dict(image_id=int(s['img_id']),category_id=l[j],score=scores[j],bbox=[x,y,a-x,d-y]))
   self.results.append((s['img_id'],dets))
 def compute_metrics(self,results):
  gt=COCO(str(ROOT/'configs/val.json'))
  dets=[d for _,ls in results for d in ls]
  if not dets:return dict(ap=0.,ap50=0.)
  ev=COCOeval_faster(gt,gt.loadRes(dets),'bbox');ev.params.imgIds=[int(i) for i,_ in results]
  ev.evaluate();ev.accumulate();p=ev.eval['precision'][:,:,:,0,-1]
  return dict(ap=float(p[p>-1].mean()),ap50=float(p[0][p[0]>-1].mean()))
@HOOKS.register_module()
class BladeHistory(Hook):
 priority='NORMAL'
 def before_train_epoch(self,runner):
  self.t=time.monotonic();self.peak=0;torch.cuda.reset_peak_memory_stats()
 def after_train_iter(self,runner,batch_idx,data_batch=None,outputs=None):
  self.peak=max(self.peak,torch.cuda.max_memory_allocated())
  if not torch.isfinite(outputs['loss']).all():raise FloatingPointError('nonfinite training loss')
 def after_val_epoch(self,runner,metrics=None):
  f=Path(runner.work_dir)/'history.json'
  h=json.loads(f.read_text()) if f.exists() else {}
  h[str(runner.epoch)]=dict(ap=metrics['blade/ap'],ap50=metrics['blade/ap50'],seconds=time.monotonic()-self.t,peak_MiB=self.peak/2**20)
  t=f.with_suffix('.tmp');t.write_text(json.dumps(h,indent=2,allow_nan=False));t.replace(f)
  print('BLADE',runner.epoch,h[str(runner.epoch)],flush=True)
