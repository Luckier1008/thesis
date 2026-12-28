import torch,mmcv,mmengine,mmdet
from mmcv.ops import nms,roi_align,MultiScaleDeformableAttention
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction
print(torch.__version__,torch.version.cuda,mmcv.__version__,mmengine.__version__,mmdet.__version__,torch.cuda.get_device_name(0))
b=torch.tensor([[0,0,5,5],[1,1,5,5]],device='cuda',dtype=torch.float)
assert nms(b,torch.tensor([.8,.7],device='cuda'),.5)[1].numel()==1
a=torch.rand(1,2,8,8,device='cuda',requires_grad=True)
roi_align(a,torch.cat([b.new_zeros(2,1),b],1),(3,3)).sum().backward()
v=torch.rand(1,4,1,8,device='cuda',requires_grad=True)
MultiScaleDeformableAttnFunction.apply(v,torch.tensor([[2,2]],device='cuda'),torch.tensor([0],device='cuda'),torch.rand(1,4,1,1,2,2,device='cuda'),torch.rand(1,4,1,1,2,device='cuda'),1).sum().backward()
assert v.grad.isfinite().all() and a.grad.isfinite().all()
print('NMS, RoIAlign and MSDeformAttn CUDA OK')
