"""Cross-check exported metrics, retained checkpoints and Excel cells."""
from evaluate import *
import sys, csv, zipfile,xml.etree.ElementTree as et
R=ROOT/'reports'
rows=json.load(open(R/'metrics.json'))
keys=[r['key'] for r in rows if r['group']=='all']
assert keys[0]=='yolo26s' and len(rows)==len(keys)*3
if '--final' in sys.argv:assert keys==list(NAMES),keys
assert len(list(csv.DictReader(open(R/'metrics.csv',encoding='utf-8-sig'))))==len(rows)
errs=list(csv.DictReader(open(R/'errors.csv',encoding='utf-8-sig')))
with zipfile.ZipFile(R/'comparison.xlsx') as z:
 assert z.testzip() is None
 for j,g in enumerate(groups,1):
  tab=et.fromstring(z.read(f'xl/worksheets/sheet{j}.xml'))
  cells={c.attrib['r']:c.findtext('{*}v') for c in tab.iterfind('.//{*}c')}
  for idx,r in enumerate([x for x in rows if x['group']==g],8):
   assert abs(float(cells['D'+str(idx)])-r['mAP50_95'])<1e-8
   assert abs(float(cells['K'+str(idx)])-100*(r['mAP50_95']-float(cells['D8'])))<1e-8
for k in keys:
 folder=ROOT/'runs'/k;meta=json.loads((folder/'benchmark.json').read_text())
 assert len(meta['forward_runs_ms'])==len(meta['end_to_end_runs_ms'])==3
 assert len(meta['curve'])==200 and set(meta['image_ids'])==set(ims)
 assert Path(meta['weights']).is_file()
 full,real,synth=[r for r in rows if r['key']==k]
 for c in ('images','boxes','TP','FP','FN'):assert full[c]==real[c]+synth[c]
 assert full['TP']+full['FN']==353
 for tag in ('FP','FN'):assert sum(e['model']==NAMES[k] and e['kind']==tag for e in errs)==full[tag]
 assert full['F1best']+1e-9>=full['F125'] and 0<=full['mAP50_95']<=1
 if k in SPECS:
  assert (folder/'latest.pth').resolve().name=='epoch_200.pth'
  assert (folder/'best.pth').resolve().name==f"best_blade_ap_epoch_{full['best_epoch']}.pth"
  assert len(json.loads((folder/'history.json').read_text()))==200
  assert zipfile.is_zipfile(folder/'best.pth') and zipfile.is_zipfile(folder/'latest.pth')
 print(k,full['mAP50_95'],full['best_epoch'],'OK')
assert len(list((R/'cases').glob('*.jpg')))==8
assert len(list((R/'figures').glob('*.png')))==4
print(f'{len(keys)} models, {len(rows)} rows, independent checks OK')
