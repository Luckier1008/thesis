"""Build strict FP32 and paired explicit-quantization engines; measure one validation pass per model."""
import ast, gc, json, statistics, time, sys
from pathlib import Path
import cv2, onnx, torch, tensorrt as trt
from ultralytics import YOLO
from ultralytics.utils.torch_utils import init_seeds
from train_kd import OUTPUT,DS
from eval_kd import truth,evaluate_dets
q=OUTPUT/'ablation_1224/deploy'
models=dict(PT='matched.pt',TRT='TRT.engine',Q0='Q0.engine',QD='QD.engine',QS='QS.engine',QO='QO.engine')
log=trt.Logger(trt.Logger.WARNING)

def save(p,content):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(content,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)

def build(key):
    outfile=q/models[key]
    fp=key=='TRT'
    source=q/('matched.onnx' if fp else f'{key}.onnx')
    meta={v.key:v.value for v in onnx.load(source).metadata_props}
    meta['args']=ast.literal_eval(meta['args'])
    meta['args']['quantize']=None if fp else 8
    assert meta['end2end']=='False'
    if not outfile.is_file():
        builder=trt.Builder(log)
        network=builder.create_network(0)
        parser=trt.OnnxParser(network,log)
        if not parser.parse(source.read_bytes()):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        cfg=builder.create_builder_config()
        cfg.builder_optimization_level=1
        cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
        cfg.clear_flag(trt.BuilderFlag.TF32)
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
        if not fp:
            cfg.set_flag(trt.BuilderFlag.INT8)
            cfg.set_flag(trt.BuilderFlag.FP16)
        blob=builder.build_serialized_network(network,cfg)
        assert blob is not None,key
        header=json.dumps(meta).encode()
        tmp=outfile.with_suffix('.tmp')
        tmp.write_bytes(len(header).to_bytes(4,'little')+header+bytes(blob))
        tmp.replace(outfile)
    runtime=trt.Runtime(log)
    data=outfile.read_bytes()
    engine=runtime.deserialize_cuda_engine(data[4+int.from_bytes(data[:4],'little'):])
    assert tuple(engine.get_tensor_shape('images'))==(1,3,1024,1024)
    inspector=engine.create_engine_inspector()
    info=json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    save(q/f'{key}.layers.json',info)
    print(key,'built',len(info['Layers']),flush=True)

def score(k):
    output=q/f'{k}.json'
    if output.exists():return
    init_seeds(0,deterministic=False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=YOLO(str(q/models[k]),task='detect')
    kw=dict(imgsz=1024,device=0,batch=1,rect=False,conf=0.001,iou=0.7,max_det=100,verbose=False,save=False)
    images=truth['images']
    def read(im):
        image=cv2.imread(str(DS/'images/val'/im['file_name']))
        assert image is not None
        return image
    preloaded=[read(im) for im in images[:60]]
    for img in preloaded[:10]: model.predict(img,**kw)
    assert not model.predictor.model.end2end
    dets=[];times=[]
    for j,im in enumerate(images):
        res=model.predict(preloaded[j] if j<60 else read(im),**kw)[0]
        if j<60:times.append({key:float(v) for key,v in res.speed.items()})
        for (x,y,u,v),c,s in zip(res.boxes.xyxy.tolist(),res.boxes.cls.tolist(),res.boxes.conf.tolist()):
            dets.append(dict(image_id=im['id'],category_id=int(c),bbox=[x,y,u-x,v-y],score=s))
    scores=evaluate_dets(dets)
    assert scores['all']['n_img']==166 and scores['all']['n_gt']==353
    forward=statistics.median(t['inference'] for t in times)
    e2e=statistics.median(sum(t.values()) for t in times)
    result=dict(name=k,model=models[k],source=json.loads((q/'source.json').read_text()),seed=0,
                gpu=torch.cuda.get_device_name(),tensorrt=trt.__version__,torch=str(torch.__version__),
                n_warmup=10,n_timed=60,scores=scores,forward_ms=forward,e2e_ms=e2e,fps=1000/e2e,times=times)
    save(q/f'{k}.dets.json',dets)
    save(output,result)
    print(k,forward,e2e,1000/e2e,scores['all'],flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    keys=sys.argv[2:] or list(models)
    for k in keys:
        if mode=='build' and k!='PT':build(k)
        if mode=='score':score(k)
        gc.collect()
        torch.cuda.empty_cache()
