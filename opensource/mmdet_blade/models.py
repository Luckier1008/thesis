from pathlib import Path
import hashlib,json,re,subprocess,concurrent.futures
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'mmdetection'
DATA=ROOT.parents[1]/'datasets/blade_defect_det'
CLASSES=('leading_edge_erosion','coating_detachment','crack')
SPECS={
'rtmdet':('RTMDet-S','rtmdet/rtmdet_s_8xb32-300e_coco',8),
'yolox':('YOLOX-S','yolox/yolox_s_8xb8-300e_coco',8),
'retinanet':('RetinaNet','retinanet/retinanet_r50_fpn_1x_coco',4),
'fcos':('FCOS','fcos/fcos_r50-caffe_fpn_gn-head_1x_coco',4),
'gfl':('GFL','gfl/gfl_r50_fpn_1x_coco',4),
'faster_rcnn':('Faster R-CNN','faster_rcnn/faster-rcnn_r50_fpn_1x_coco',4),
'cascade_rcnn':('Cascade R-CNN','cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco',2),
'deformable_detr':('Deformable DETR','deformable_detr/deformable-detr_r50_16xb2-50e_coco',2)}
NAMES={'yolo26s':'YOLO26s',**{k:v[0] for k,v in SPECS.items()},'yolov8s':'YOLOv8s','rtdetr':'RT-DETRv2-S','dfine':'D-FINE-S'}
def fetch(k):
 spec=SPECS[k][1]; meta=(REPO/'configs'/spec.split('/')[0]/'metafile.yml').read_text()
 url=re.search(r'Weights:\s*(https://\S+)',meta.split('Config: configs/'+spec+'.py')[1]).group(1)
 p=ROOT/'weights'/f'{k}.pth'; tmp=p.with_suffix('.part')
 if not p.exists():
  import time
  start=tmp.stat().st_size if tmp.exists() else 0
  headers=subprocess.check_output(['curl','-fsSIL','--retry','5','--max-time','40',url]).decode()
  size=int(re.findall(r'(?i)content-length: (\d+)',headers)[-1])
  def chunk(a):
   end=min(a+8388608,size)-1
   path=ROOT/'build'/f'{k}.{a}'
   for attempt in range(5):
    if path.exists() and path.stat().st_size==end-a+1:return path
    subprocess.run(['curl','-fsSL','--range',f'{a}-{end}','--connect-timeout','12','--max-time','300','-o',str(path),url])
   raise RuntimeError((k,a,end))
  with concurrent.futures.ThreadPoolExecutor(5) as ex:
   for path in ex.map(chunk,range(start,size,8388608)):
    with tmp.open('ab') as out:out.write(path.read_bytes())
    path.unlink()
 digest=hashlib.file_digest(open(p if p.exists() else tmp,'rb'),'sha256').hexdigest()
 if not digest.startswith(url[-12:-4]):raise RuntimeError((k,url,digest))
 if not p.exists():tmp.replace(p)
 print(k,digest,flush=True);return dict(url=url,sha256=digest)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(4) as pool:
  jobs={k:pool.submit(fetch,k) for k in SPECS}
  (ROOT/'weights/manifest.json').write_text(json.dumps({k:j.result() for k,j in jobs.items()},indent=2))
