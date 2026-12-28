"""Check the seed, run, image count, weakly rounded training losses and full-precision COCO metrics."""
import csv,json,hashlib,sys
from pathlib import Path
import yaml
from run_kd import OUT
from eval_kd import evaluate_dets
p=OUT/'ablation_1224'
folders={
'A':'kd_base_s0','B':'kd_spatial_s0','C':'kd_low_s0','H':'kd_high_s0',
'E1':'joint_sweep/kd_joint_w0.1_s0','E2':'joint_sweep/kd_joint_w0.2_s0',
'E3':'joint_sweep/kd_joint_w0.3_s0','E4':'ablation_1224/kd_joint_w0.4_s0','E5':'kd_joint_s0',
'G':'ablation_1224/kd_joint_w3.0_s0','W':'ablation_1224/kd_base_size_s0',
'EW':'reweight/kd_joint_w0.3_size_s0'}
def read(f):return json.loads(f.read_text())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def inspect(k,folder):
    meta=read(folder/'trained.json')
    args=yaml.safe_load((folder/'args.yaml').read_text())
    assert args['seed']==0 and meta['seed']==0 and args['epochs']==200 and args['batch']==8
    assert args['imgsz']==1024 and args['optimizer']=='AdamW' and abs(args['lr0']-.001429)<1e-8
    assert args['mosaic']==1 and args['close_mosaic']==10 and args['amp'] and args['rect']==False
    assert meta.get('reweight','none')==('size' if k in ('W','EW') else 'none')
    if k in ('W','EW'):assert meta['size_gamma']==0.5
    r=read(folder/'initial.json')
    assert r==read(OUT/('kd_base_s0' if k in ('A','W') else 'kd_joint_s0')/'initial.json')
    rows=list(csv.DictReader((folder/'results.csv').open()))
    assert len(rows)==200 and int(rows[-1]['epoch'])==200
    if k in ('C','H','E1','E2','E3','E4','E5','G','EW'):
        weight=dict(C=0,H=.5,E1=.1,E2=.2,E3=.3,E4=.4,E5=.5,G=3.,EW=.3)[k]
        for row in rows:
            pred=sum(w*(float(row.get(f'train/p{i}_low',0))+weight*float(row.get(f'train/p{i}_high',0))) for i,w in [(3,2),(4,1)])/30
            if k=='G':pred*=1.3/4
            assert abs(pred-float(row['train/dis_loss']))<.00004,(k,pred,row)
    values,=[r for r in read(folder/'metrics.json') if r['stage']=='best' and r['split']=='all']
    assert values['n_img']==166 and values['n_gt']==353 and values['seed']==0
    raw=folder.with_name(folder.name+'_val')/'coco_dets.json'
    recalc=evaluate_dets(read(raw))
    for f in ('mAP50','mAP50_95','AP_S','AP_M','AP_L','AP75','AP_erosion','AP_coating','AP_crack','R_lt8','R_lt16'):
        assert abs(values[f]-recalc['all'][f])<1e-6,(f,k)
    times=[float(r['time']) for r in rows]
    segments=[a for a,b in zip(times,times[1:]) if b<a]+[times[-1]]
    return dict(metrics=values,subsets=recalc,source=str(folder),initial=r,weights_sha256=digest(folder/'weights/best.pt'),detections_sha256=digest(raw),seconds=sum(segments),segment_seconds=segments)
if __name__=='__main__':
    report={}
    for k,sub in folders.items():
        if not (OUT/sub/'metrics.json').exists() and '--partial' in sys.argv:continue
        report[k]=inspect(k,OUT/sub)
        a=report[k]['metrics']
        print(k,a['best_epoch'],*(round(a[m],3) for m in ['mAP50','mAP50_95','AP_S','AP_M','AP_L','R_lt8']))
    if '--partial' not in sys.argv:assert len(report)==12
    (p/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
