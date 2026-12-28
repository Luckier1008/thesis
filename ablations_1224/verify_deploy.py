"""Read-only check of shared calibration, explicit Q/DQ, checkpoint, predictions, and medians."""
import json,hashlib,statistics,sys
from collections import Counter
import onnx
from onnx import numpy_helper
from train_kd import DS, OUTPUT
from eval_kd import evaluate_dets
p=OUTPUT/'ablation_1224'
d=p/'deploy'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def config(key):
    m=onnx.load(d/(key+'.onnx'))
    refs={out:n for n in m.graph.node for out in n.output}
    params={v.name:numpy_helper.to_array(v) for v in m.graph.initializer}
    targets={}
    for n in m.graph.node:
        if n.op_type in ['QuantizeLinear','DequantizeLinear']:continue
        for j,x in enumerate(n.input):
            if x not in refs or refs[x].op_type!='DequantizeLinear':continue
            dq=refs[x];quant=refs[dq.input[0]]
            assert quant.op_type=='QuantizeLinear' and dq.input[1:]==quant.input[1:]
            sc,zero=[params[a] for a in dq.input[1:]]
            assert (sc>0).all() and (zero==0).all()
            targets.setdefault(n.name,[]).append((j,quant.input[0],sc.tobytes()))
    return targets
src=read(d/'source.json')
assert sha(d/'matched.pt')==sha(__import__('pathlib').Path(src['path']))==src['sha256']
train={im['file_name'] for im in read(DS/'annotations/instances_train.json')['images']}
val={im['file_name'] for im in read(DS/'annotations/instances_val.json')['images']}
files=read(d/'ranges.json')['files']
assert len(set(files))==len(files)==64 and set(files)<=train and not set(files)&val
coverage=read(d/'coverage.json')
base=config('Q0')
for g,n in [('0',0),('D',8),('S',6),('O',6)]:
    v=config('Q'+g)
    assert set(v)==set(coverage[g]) and len(v)==115+n
    assert all(v[k]==b for k,b in base.items())
    assert all(coverage[g][k]==g for k in set(v)-set(base))
    print('Q'+g,'checked:',len(v),'ops, 115 matching scales and inputs')
if '--graphs' in sys.argv:raise SystemExit
for key in ['PT','TRT','Q0','QD','QS','QO']:
    metrics=read(d/(key+'.json'))
    assert metrics['source']==src and metrics['seed']==0
    scores=evaluate_dets(read(d/(key+'.dets.json')))
    assert scores==metrics['scores']
    times=metrics['times']
    assert metrics['n_warmup']==10 and len(times)==metrics['n_timed']==60
    assert statistics.median(t['inference'] for t in times)==metrics['forward_ms']
    assert statistics.median(sum(t.values()) for t in times)==metrics['e2e_ms']
    if key!='PT':
        info=read(d/(key+'.layers.json'))['Layers']
        fmt=Counter(o.get('Format/Datatype','') for layer in info for o in layer.get('Outputs',[]) if isinstance(o,dict))
        assert any('int8' in name.lower() for name in fmt)==(key!='TRT'),(key,fmt)
        print(key,dict(fmt))
    print(key, 'AP50:95',scores['all']['mAP50_95'],'ms',metrics['e2e_ms'])
