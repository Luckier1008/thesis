"""Collect one shared set of training-only max ranges and write four explicit Q/DQ graphs."""
from collections import Counter
from copy import deepcopy
import json, re
import cv2, numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, numpy_helper as N
from ultralytics.data.augment import LetterBox
from train_kd import OUTPUT, DS
Q=OUTPUT/'ablation_1224/deploy'
model=onnx.load(Q/'matched.onnx')
initial={a.name:N.to_array(a) for a in model.graph.initializer}

def group(n):
    if n.op_type=='Conv':
        return 'O' if re.fullmatch(r'/model\.28/cv[23]\.\d/cv[23]\.\d\.2/Conv',n.name) else 'B'
    if n.op_type=='MatMul' and n.name.startswith(('/model.13/','/model.18/')):return 'D'
    if n.op_type in ('MatMul','Softmax') and n.name.startswith(('/model.14/','/model.19/')):return 'S'
    return '-'

def calibrate():
    names=sorted({x for n in model.graph.node if group(n)!='-' for x in n.input[:2] if x not in initial})
    probe=deepcopy(model)
    del probe.graph.output[:]
    for i,x in enumerate(names):
        k=f'probe_{i}'
        probe.graph.node.extend([H.make_node('Abs',[x],[k+'abs']), H.make_node('ReduceMax',[k+'abs'],[k],keepdims=0)])
        probe.graph.output.append(H.make_tensor_value_info(k,onnx.TensorProto.FLOAT,[]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    ort_sess=ort.InferenceSession(probe.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    files=sorted(im['file_name'] for im in json.loads((DS/'annotations/instances_train.json').read_text())['images'])
    assert len(files)==459
    selected=np.random.default_rng(0).choice(files,size=64,replace=False).tolist()
    pad=LetterBox(new_shape=(1024,1024),auto=False,stride=32)
    mx=np.zeros(len(names))
    for i,name in enumerate(selected):
        im=cv2.imread(str(DS/'images/train'/name))
        inp=np.ascontiguousarray(pad(image=im)[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
        mx=np.maximum(mx,np.asarray(ort_sess.run(None,{'images':inp})).ravel())
        if (i+1)%8==0: print('calibration',i+1,len(names),flush=True)
    assert np.all(np.isfinite(mx))
    return dict(files=selected,amax=dict(zip(names,mx.tolist())),seed=0)

def build(v,amax):
    m=deepcopy(model)
    sequence=list(m.graph.node)
    del m.graph.node[:]
    scales={}; targets={}
    def qdq(x,channel):
        if x in scales:return scales[x]
        k='ab_'+str(len(scales))
        if x in initial:
            a=np.abs(initial[x])
            peak=a.max(axis=(1,2,3)) if channel else a.max()
        else:peak=amax[x]
        sc=np.asarray(np.maximum(peak/127.,1.e-10),np.float32)
        z=np.zeros_like(sc,dtype=np.int8)
        m.graph.initializer.extend([N.from_array(sc,k+'_s'),N.from_array(z,k+'_z')])
        kw=dict(axis=0) if channel else {}
        for op,src,dst in [('QuantizeLinear',x,k+'_q'),('DequantizeLinear',k+'_q',k+'_dq')]:
            m.graph.node.append(H.make_node(op,[src,k+'_s',k+'_z'],[dst],name=dst,**kw))
        scales[x]=k+'_dq'
        return scales[x]
    for n in sequence:
        g=group(n)
        if g in ('B',v):
            targets[n.name]=g
            for j,x in enumerate(list(n.input[:2])):
                n.input[j]=qdq(x,n.op_type=='Conv' and j==1)
        m.graph.node.append(n)
    onnx.checker.check_model(m)
    onnx.save(m,Q/f'Q{v}.onnx')
    print('Q'+v,Counter(targets.values()),len(scales))
    return targets

if __name__=='__main__':
    path=Q/'ranges.json'
    assert Counter(group(n) for n in model.graph.node if group(n)!='-')==dict(B=115,D=8,S=6,O=6)
    if not path.exists():path.write_text(json.dumps(calibrate(),indent=2))
    mx=json.loads(path.read_text())['amax']
    t={v:build(v,mx) for v in '0DSO'}
    for v in 'DSO':assert {k for k in t[v] if t[v][k]=='B'}==set(t['0'])
    (Q/'coverage.json').write_text(json.dumps(t,indent=2))
