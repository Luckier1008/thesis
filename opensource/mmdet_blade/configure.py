from models import *
import math,copy
from mmengine.config import Config
def config(k,batch=None,smoke=False):
 name,spec,default=SPECS[k];bs=batch or default
 c=Config.fromfile(str(REPO/'configs'/(spec+'.py')))
 c.custom_imports=dict(imports=['blade_ext'],allow_failed_imports=False)
 c.work_dir=str(ROOT/('build/smoke' if smoke else 'runs')/k)
 c.randomness=dict(seed=0,deterministic=False)
 c.load_from=str(ROOT/'weights'/f'{k}.pth');c.resume=False
 c.model.backbone.init_cfg=None
 if 'roi_head' in c.model:
  heads=c.model.roi_head.bbox_head
  for head in heads if isinstance(heads,list) else [heads]:head.num_classes=3
  test=c.model.test_cfg.rcnn
 else:
  c.model.bbox_head.num_classes=3
  test=c.model.test_cfg
 test.max_per_img=100
 if k!='deformable_detr':test.score_thr=.001
 c.model.data_preprocessor.batch_augments=None
 def ds(split,pipe):
  d=dict(type='CocoDataset',metainfo=dict(classes=CLASSES),ann_file=str(ROOT/f'configs/{split}.json'),data_prefix=dict(img=str(DATA/'images'/split)),filter_cfg=dict(filter_empty_gt=False,min_size=1),pipeline=pipe,test_mode=split=='val')
  if smoke:d['indices']=24 if split=='train' else 12
  return d
 load=[dict(type='BladeLoad'),dict(type='LoadAnnotations',with_bbox=True)]
 resize=dict(type='Resize',scale=(1024,1024),keep_ratio=True)
 pad=dict(type='Pad',size=(1024,1024),pad_val=dict(img=(114,114,114)))
 pack=dict(type='PackDetInputs');flip=dict(type='RandomFlip',prob=.5)
 def scale_pipe(pipe):
  p=copy.deepcopy(pipe)
  for a in p:
   if a.type=='LoadImageFromFile':a.type='BladeLoad'
   if a.type=='CachedMosaic':a.max_cached_images=12
   if a.type=='RandomAffine':a.border=(-512,-512)
   for x in ('scale','img_scale','crop_size','size'):
    if x in a:a[x]=tuple(int(i*1.6) for i in a[x])
  return p
 if k=='rtmdet':
  p=scale_pipe(c.train_pipeline)
  p.insert(2,resize)
  h=c.custom_hooks[1];h.switch_epoch=187;h.switch_pipeline=scale_pipe(c.train_pipeline_stage2)
  c.train_pipeline_stage2=h.switch_pipeline
  train=ds('train',p)
 elif k=='yolox':
  p=scale_pipe(c.train_pipeline)
  next(a for a in p if a.type=='FilterAnnotations').keep_empty=False
  train=dict(type='MultiImageMixDataset',dataset=ds('train',load+[resize]),pipeline=p)
  c.custom_hooks[0].num_last_epochs=9
 elif k=='deformable_detr':
  p=load+[flip,dict(type='RandomChoice',transforms=[[resize],[dict(type='RandomChoiceResize',scales=[(400,2048),(500,2048),(600,2048)],keep_ratio=True),dict(type='RandomCrop',crop_type='absolute_range',crop_size=(384,600),allow_negative_crop=True),resize]]),pad,pack]
  train=ds('train',p)
 else:
  p=load+[resize,flip,pad,pack];train=ds('train',p)
 c.train_pipeline=p
 c.test_pipeline=[dict(type='BladeLoad'),resize,pad,dict(type='LoadAnnotations',with_bbox=True),dict(type='PackDetInputs',meta_keys=('img_id','img_path','ori_shape','img_shape','scale_factor'))]
 def loader(d,b,workers,shuffle):
  return dict(batch_size=b,num_workers=workers,persistent_workers=True,pin_memory=True,prefetch_factor=2,sampler=dict(type='DefaultSampler',shuffle=shuffle),dataset=d)
 c.train_dataloader=loader(train,bs,2 if smoke else 6,True)
 c.val_dataloader=loader(ds('val',c.test_pipeline),min(4,bs),2 if smoke else 3,False)
 c.test_dataloader=c.val_dataloader
 c.val_evaluator=dict(type='BladeMetric');c.test_evaluator=c.val_evaluator
 c.train_cfg=dict(type='EpochBasedTrainLoop',max_epochs=1 if smoke else 200,val_interval=1)
 c.val_cfg=dict(type='ValLoop');c.test_cfg=dict(type='TestLoop')
 c.optim_wrapper.update(type='AmpOptimWrapper',loss_scale='dynamic',accumulative_counts=8//bs)
 lr=c.optim_wrapper.optimizer.lr*8/(256 if k=='rtmdet' else c.auto_scale_lr.base_batch_size)
 c.optim_wrapper.optimizer.lr=lr;c.auto_scale_lr=dict(enable=False,base_batch_size=8)
 warm=dict(type='LinearLR',start_factor=.001,by_epoch=False,begin=0,end=3*math.ceil(459/bs))
 if k in ('rtmdet','yolox'):
  end=190 if k=='yolox' else 200;start=3 if k=='yolox' else 100
  c.param_scheduler=[warm,dict(type='CosineAnnealingLR',eta_min=lr*.05,begin=start,end=end,T_max=end-start,by_epoch=True,convert_to_iter_based=True)]
  if k=='yolox':c.param_scheduler[0]=dict(type='mmdet.QuadraticWarmupLR',by_epoch=True,begin=0,end=3,convert_to_iter_based=True)
 else:
  c.param_scheduler=[warm,dict(type='MultiStepLR',begin=0,end=200,by_epoch=True,milestones=[160] if k=='deformable_detr' else [133,183],gamma=.1)]
 c.default_hooks.checkpoint=dict(type='CheckpointHook',interval=1,max_keep_ckpts=2,save_best='blade/ap',rule='greater',save_last=True)
 c.default_hooks.logger.interval=1 if smoke else 20
 c.custom_hooks=[*c.get('custom_hooks',[]),dict(type='BladeHistory')]
 for x in ('train_dataset','dataset_type','data_root','base_lr','img_scale','checkpoint','num_last_epochs','max_epochs','stage2_num_epochs','interval','tta_model','tta_pipeline'):
  c.pop(x,None)
 return c
if __name__=='__main__':
 for k in SPECS:
  c=config(k);c.dump(str(ROOT/'configs'/f'{k}.py'));print(k,c.optim_wrapper.optimizer.lr)
