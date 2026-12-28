from models import *
from faster_coco_eval import COCO,COCOeval_faster
import numpy as np,collections,math
from PIL import Image,ImageDraw,ImageFont
gt=json.load(open(ROOT/'configs/val.json'))
ims={i['id']:i for i in gt['images']}
groups={'all':set(ims),'real':{i for i,v in ims.items() if v['file_name'].startswith(('blocky_','slender_'))}}
groups['synthetic']=groups['all']-groups['real']
assert list(map(len,groups.values()))==[166,70,96]
byim=collections.defaultdict(list)
for a in gt['annotations']:byim[a['image_id']].append(a)
def iou(a,b):
 x,y,w,h=a;u,v,r,s=b
 inter=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
 return inter/(w*h+r*s-inter)
def match(dets,ids):
 g=[a for i in ids for a in byim[i]];taken=set();rank=[];errors=collections.defaultdict(list)
 for d in sorted(dets,key=lambda d:-d['score']):
  cand=[a for a in byim[d['image_id']] if a['category_id']==d['category_id'] and a['id'] not in taken]
  ov,target=max(((iou(a['bbox'],d['bbox']),a['id']) for a in cand),default=(0,None))
  ok=ov>=.5
  if ok:taken.add(target)
  rank.append((d['score'],int(ok),d['category_id']))
  if d['score']>=.25:errors[d['image_id']].append(('TP' if ok else 'FP',d))
 matched=set()
 for i in ids:
  for flag,d in errors[i]:
   if flag=='TP':
    cand=[a for a in byim[i] if a['category_id']==d['category_id'] and a['id'] not in matched]
    matched.add(max((iou(a['bbox'],d['bbox']),a['id']) for a in cand)[1])
  for a in byim[i]:
   if a['id'] not in matched:errors[i].append(('FN',a))
 scores,tp,cat=np.array(rank,float).reshape(-1,3).T
 n=len(g);res={}
 def at(t,suffix):
  keep=scores>=t;nt=int(tp[keep].sum());p=int(keep.sum())
  res.update({'P'+suffix:nt/max(1,p),'R'+suffix:nt/n,'F1'+suffix:2*nt/(p+n)})
  if suffix=='25':
   res.update(TP=nt,FP=p-nt,FN=n-nt)
   for j,c in enumerate(CLASSES):
    count=sum(a['category_id']==j for a in g)
    res['R_'+c]=float(tp[keep&(cat==j)].sum()/count) if count else None
 at(.25,'25')
 if len(tp):
  ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
  f=2*np.cumsum(tp)/(np.arange(len(tp))+1+n)
  opt=float(scores[ends[np.argmax(f[ends])]])
 else:opt=.25
 res['best_conf']=opt;at(opt,'best')
 return res,errors
def evaluate(k):
 folder=ROOT/'runs'/k;meta=json.loads((folder/'benchmark.json').read_text());pred=json.loads((folder/'predictions.json').read_text())
 assert sorted(meta['image_ids'])==sorted(ims)
 assert max(collections.Counter(d['image_id'] for d in pred).values(),default=0)<=100
 assert all(d['category_id'] in range(3) and d['image_id'] in ims and .001<=d['score']<=1 and all(map(math.isfinite,d['bbox'])) for d in pred)
 rows=[]
 for group,ids in groups.items():
  d=[a for a in pred if a['image_id'] in ids]
  metrics,errors=match(d,ids)
  base=COCO(str(ROOT/'configs/val.json'))
  if d:
   ev=COCOeval_faster(base,base.loadRes(d),'bbox');ev.params.imgIds=sorted(ids);ev.evaluate();ev.accumulate()
   pr=ev.eval['precision'][:,:,:,:,-1]
  else:pr=np.zeros((10,101,3,4))
  def ap(t=slice(None),c=slice(None),a=0):
   p=pr[t,:,c,a];return float(p[p>-1].mean()) if (p>-1).any() else None
  row=dict(model=NAMES[k],key=k,group=group,images=len(ids),boxes=sum(len(byim[i]) for i in ids),mAP50=ap(0),mAP50_95=ap(),mAP75=ap(5),AP_S=ap(a=1),AP_M=ap(a=2),AP_L=ap(a=3),**metrics)
  for j,c in enumerate(CLASSES):row.update({'AP50_'+c:ap(0,j),'AP_'+c:ap(c=j)})
  for col in ('params_M','all_params_M','GFLOPs','weights_MiB','ms','fps','e2e_ms','training_min','peak_MiB','best_epoch'):row[col]=meta.get(col)
  rows.append(row)
  if group=='all':
   (folder/'cases.json').write_text(json.dumps(errors))
   print(k,group,row['mAP50'],row['mAP50_95'],row['TP'],row['FP'],row['FN'])
 (folder/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
 return rows
if __name__=='__main__':
 import sys
 for k in sys.argv[1:] or NAMES:
  if (ROOT/'runs'/k/'benchmark.json').exists():evaluate(k)
