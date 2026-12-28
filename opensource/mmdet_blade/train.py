"""Launch one MMEngine experiment. Training and probes have separate work dirs."""
import argparse,os,sys
from configure import *
import torch
from mmengine.runner import Runner
from mmdet.utils import register_all_modules
import blade_ext
def main():
 p=argparse.ArgumentParser();p.add_argument('model',choices=SPECS)
 p.add_argument('--batch',type=int,choices=[1,2,4,8]);p.add_argument('--smoke',action='store_true')
 a=p.parse_args();k=a.model
 register_all_modules()
 cfg=config(k,a.batch,a.smoke)
 work=Path(cfg.work_dir);work.mkdir(exist_ok=True,parents=True)
 if not a.smoke:
  cfg.dump(str(ROOT/'configs'/f'{k}.py'))
  if (work/'history.json').exists():
   import zipfile
   hist=json.loads((work/'history.json').read_text())
   # The normal checkpoint is saved before validation. Resume only a validated epoch.
   for idx in sorted(map(int,hist),reverse=True):
    saved=work/f'epoch_{idx}.pth'
    if saved.exists() and zipfile.is_zipfile(saved):
     cfg.resume=True;cfg.load_from=str(saved);break
   if not cfg.resume and len(hist)>1:raise RuntimeError('No complete validated checkpoint found')
 if not cfg.resume:
  w=Path(cfg.load_from)
  expected=json.loads((ROOT/'weights/manifest.json').read_text())[k]['sha256']
  assert hashlib.file_digest(w.open('rb'),'sha256').hexdigest()==expected
 runner=Runner.from_cfg(cfg)
 if not cfg.resume:
  state=torch.load(w,map_location='cpu',weights_only=False)['state_dict']
  own=runner.model.state_dict()
  matched={n for n,t in state.items() if n in own and t.shape==own[n].shape}
  ratio=sum(own[n].numel() for n in matched)/sum(t.numel() for t in own.values())
  print('COCO shape-compatible fraction:',ratio,'excluded tensors:',[n for n in own if n not in matched and not n.endswith('num_batches_tracked')][:30],flush=True)
  assert ratio>.85,ratio
  del state,own
 runner.train()
 hist=json.loads((work/'history.json').read_text())
 assert set(map(int,hist))==set(range(1,cfg.train_cfg.max_epochs+1))
 best=max(hist,key=lambda e:hist[e]['ap'])
 path=work/f'best_blade_ap_epoch_{best}.pth'
 assert path.is_file(),path
 for alias,target in [('best.pth',path),('latest.pth',Path((work/'last_checkpoint').read_text().strip()))]:
  link=work/alias
  if link.is_symlink():link.unlink()
  link.symlink_to(target.name)
 print('COMPLETE',k,best,hist[best],flush=True)
if __name__=='__main__':main()
