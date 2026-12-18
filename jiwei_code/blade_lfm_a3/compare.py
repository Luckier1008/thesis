"""Re-evaluate the A0, A3, HS-FPN-LFM and joint runs from their saved detections."""
from pathlib import Path
import argparse
from collections import defaultdict
import json
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from faster_coco_eval import COCO, COCOeval_faster

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'ultralytics'
sys.path.insert(0, str(REPO))
from blade import coco_eval as ev
from ultralytics.nn.tasks import load_checkpoint

RUNS = ev.RUNS
CONFIGS = dict(A0='crop_a0', A3='crop_a3', LFM='yolo26s-hsfpn-lfm', Joint='yolo26s-hsfpn-lfm-a3')
truth = json.loads(Path(ev.GT).read_text())
images = {v['id']: v for v in truth['images']}
real = {i for i,v in images.items() if v['file_name'].startswith(('blocky_', 'slender_'))}
by_img = defaultdict(list)
bins = {}
for a in truth['annotations']:
    by_img[a['image_id']].append(a)
    p = np.array(a['segmentation'][0]).reshape(4, 2)
    im = images[a['image_id']]
    s = np.linalg.norm(np.diff(p[:3],axis=0),axis=1).min()*1024/max(im['width'],im['height'])
    bins[a['id']] = int(np.searchsorted([8,16,32],s,side='right'))
assert len(real)==70 and len(images)==166 and len(bins)==353 and list(bins.values()).count(0)==124


def ap_for_subset(gt, dt, ids):
    evaluation = COCOeval_faster(gt,dt,'bbox')
    evaluation.params.imgIds = list(ids)
    evaluation.evaluate()
    evaluation.accumulate()
    p = np.asarray(evaluation.eval['precision'])
    return dict(mAP50=ev.ap(p,0), mAP50_95=ev.ap(p), mAP75=ev.ap(p,5),
                AP_small=ev.ap(p,area=1), AP_medium=ev.ap(p,area=2), AP_large=ev.ap(p,area=3),
                **{'AP_'+c: ev.ap(p,None,k) for k,c in enumerate(ev.CLS)},
                **{'AP50_'+c: ev.ap(p,0,k) for k,c in enumerate(ev.CLS)})


def operating_point(dets, threshold=.25, max_fp=None):
    # Preserve the source order for equal scores. Apply the same threshold to all classes.
    matched = set()
    real_fp = fp = 0
    floor = None
    for d in sorted(dets,key=lambda x:-x['score']):
        if d['score'] < threshold:
            break
        gt = [a for a in by_img[d['image_id']] if a['id'] not in matched and a['category_id']==d['category_id']]
        score = ev.iou([d['bbox']],[a['bbox'] for a in gt])[0]
        if len(gt) and score.max() >= .5:
            matched.add(gt[score.argmax()]['id'])
        elif fp == max_fp:
            if floor == d['score']:
                return operating_point(dets, np.nextafter(floor, np.inf))
            break
        else:
            fp += 1
            real_fp += int(d['image_id'] in real)
        floor = d['score']
    real_hit = {a['id'] for a in truth['annotations'] if a['image_id'] in real and a['id'] in matched}
    def by_bin(ids):
        return [sum(bins[i]==n for i in ids) for n in range(4)]
    return dict(tp=len(matched),fp=fp,tp_by_bin=by_bin(matched),real_tp=len(real_hit),real_fp=real_fp,
                real_by_bin=by_bin(real_hit),score_floor=floor,matched_ids=sorted(matched))


def lfm_last():
    # Isolate the additional evaluation from the original LFM experiment.
    where = HERE/'lfm_last_dets.json'
    if not where.exists():
        with TemporaryDirectory(dir=HERE) as tmp:
            previous = ev.RUNS
            try:
                ev.RUNS = Path(tmp)
                name = CONFIGS['LFM']
                (ev.RUNS/name).symlink_to(RUNS/name,target_is_directory=True)
                summary = ev.evaluate(name,weights='last')
                (HERE/'lfm_last.json').write_text(json.dumps(summary,indent=2))
                (ev.RUNS/f'{name}_val/coco_dets_last.json').replace(where)
            finally:
                ev.RUNS = previous
    return where


def gains(model,stage):
    net = load_checkpoint(str(RUNS/model/'weights'/f'{stage}.pt'),device='cpu')[0].float()
    values = {}
    for layer,level in [(18,'P3'),(13,'P4')]:
        mod = net.model[layer]
        assert mod.learn and mod.dct
        x = mod.gains().detach().numpy()
        values[level] = dict(mean=x.mean(0).tolist(),sd=x.std(0).tolist(),
                             mean_abs_offset=float(abs(x-np.array([0.,0.,1.,1.])).mean()),
                             nonzero=int(np.count_nonzero(mod.gain.detach().numpy())))
    return values


def summarize(tag, stage):
    name = CONFIGS[tag]
    folder = RUNS/(name+'_val')
    if tag=='LFM' and stage=='last':
        path = lfm_last()
    else:
        path = folder/('coco_dets.json' if stage=='best' else 'coco_dets_last.json')
    dets = json.loads(path.read_text())
    gt = COCO(ev.GT)
    dt = gt.loadRes(str(path))
    row = ap_for_subset(gt,dt,images)
    row['real'] = ap_for_subset(gt,dt,real)
    row['synth'] = ap_for_subset(gt,dt,images.keys()-real)
    row['fp'] = ev.fp_stats(gt,dets)
    row['at25'] = operating_point(dets)
    row['fp62'] = operating_point(dets,threshold=0,max_fp=62)
    assert (row['fp']['TP'],row['fp']['FP'])==(row['at25']['tp'],row['at25']['fp'])
    if tag=='Joint':
        ref = json.loads((HERE/f'coco_{stage}.json').read_text())[name]
    elif tag=='LFM':
        ref = (json.loads((RUNS/'coco_eval_all.json').read_text())['coco'][name] if stage=='best'
               else json.loads((HERE/'lfm_last.json').read_text()))
    else:
        ref = json.loads((RUNS/('coco_eval_crop.json' if stage=='best' else 'coco_eval_crop_last.json')).read_text())[name]
    for k in row.keys() & ref.keys():
        assert row[k]==ref[k],(tag,stage,k,row[k],ref[k])
    if tag in ('LFM','Joint'):
        row['gains'] = gains(name,stage)
    return row


def analyze(tag, partial=False):
    name = CONFIGS[tag]
    df = pd.read_csv(RUNS/name/'results.csv')
    assert df.epoch.tolist()==list(range(1,201))
    curve = 100*df['metrics/mAP50-95(B)']
    row = dict(name=name,peak_epoch=int(curve.idxmax()+1),peak_ap=float(curve.max()),
               mean50=float(curve.tail(50).mean()),sd50=float(curve.tail(50).std()),
               minutes=float(df.time.iloc[-1]/60),ul_val=100*json.loads((RUNS/(name+'_val')/'val_metrics.json').read_text())['mAP50_95'])
    for stage in (['best'] if partial else ['best','last']):
        row[stage] = summarize(tag,stage)
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls-only',action='store_true')
    partial = parser.parse_args().controls_only
    results = {}
    for tag in CONFIGS:
        if partial and tag=='Joint':
            continue
        r = analyze(tag,partial)
        results[tag] = r
        s = r['best']
        print(tag,r['peak_epoch'],s['mAP50_95'],s['real']['mAP50_95'],s['fp'],s['at25']['tp_by_bin'],s['fp62']['tp_by_bin'])
    if not partial:
        for k in ('mAP50_95','mAP50','mAP75','AP_small','AP_medium','AP_large','AP_crack','AP_coating','AP_erosion'):
            a,b,c,d = [row['best'][k] for row in results.values()]
            print(k,'delta over A0, A3, LFM and interaction:',[round(x,1) for x in [d-a,d-b,d-c,(d-c)-(b-a)]])
        (HERE/'comparison.json').write_text(json.dumps(results,indent=2))
