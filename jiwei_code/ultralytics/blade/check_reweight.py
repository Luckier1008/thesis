"""Numerical checks of the instance-weighted detection loss on real training labels (no training)."""

import random

import torch

import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, InstanceWeightedDetectionLoss

from train_kd import DS, TRAIN_COUNTS, class_counts

print("ultralytics from", ultralytics.__file__)
assert "thesis-kd" in ultralytics.__file__
torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DetectionModel("yolo26s-hsfpn-lfm.yaml", nc=3, verbose=False).to(device)
model.args = get_cfg(overrides=dict(epochs=200))
model.train()

files = sorted((DS / "labels/train").glob("*.txt"))
files.sort(key=lambda f: -len(f.read_text().split()))  # busiest images: mixed classes and sizes
rows = []
bs = 4
for b, f in enumerate(files[:bs]):
    for line in f.read_text().splitlines():
        c, x, y, w, h = map(float, line.split()[:5])
        rows.append([b, c, x, y, w, h])
t = torch.tensor(rows, device=device)
batch = dict(batch_idx=t[:, 0], cls=t[:, 1:2], bboxes=t[:, 2:])
img = torch.rand(bs, 3, 1024, 1024, device=device)
with torch.autocast(device, dtype=torch.float16):
    preds = model(img)
print("ground truths in batch:", len(t), "per class:", torch.bincount(t[:, 1].long(), minlength=3).tolist())


def criterion(weighting):
    if weighting is None:
        model.__dict__.pop("loss_weighting", None)
    else:
        model.loss_weighting = weighting
    crit = model.init_criterion()
    assert isinstance(crit, E2ELoss)
    assert isinstance(crit.one2many, InstanceWeightedDetectionLoss) == (weighting is not None)
    return crit


counts = class_counts()
assert tuple(counts) == TRAIN_COUNTS
plain_loss, plain_items = criterion(None)(preds, batch)
zero = dict(cls_beta=0.0, size_gamma=0.0, class_counts=counts)
zero_loss, _ = criterion(zero)(preds, batch)
print("1) unweighted:", plain_loss.tolist(), "  beta=gamma=0:", zero_loss.tolist())
assert torch.allclose(plain_loss, zero_loss, rtol=1e-5, atol=1e-6)

# 2) normalization and direction of the weights, captured from the real assignment of both branches
both = dict(cls_beta=1.0, size_gamma=0.5, class_counts=counts, size_ref=32.0, size_clip=(0.5, 2.0))
crit = criterion(both)
captured = []
for branch in (crit.one2many, crit.one2one):
    hook = branch.anchor_weights

    def spy(gt_labels, gt_bboxes, target_gt_idx, fg_mask, target_scores, _hook=hook, _branch=branch):
        w = _hook(gt_labels, gt_bboxes, target_gt_idx, fg_mask, target_scores)
        captured.append((_branch, gt_labels, gt_bboxes, target_gt_idx, fg_mask, target_scores, w))
        return w

    branch.anchor_weights = spy
weighted_loss, _ = crit(preds, batch)
print("   weighted (both):", weighted_loss.tolist())
assert not torch.allclose(plain_loss, weighted_loss)
print("   class prior:", crit.one2many.cls_prior.tolist())
for name, (branch, gl, gb, idx, fg, ts, w) in zip(("o2m", "o2o"), captured):
    mass = ts.float().sum(-1) * fg
    lhs, rhs = (mass * w).sum().item(), mass.sum().item()
    assert abs(lhs - rhs) < 1e-5 * max(rhs, 1), (lhs, rhs)
    assert torch.all(w[~fg] == 1)
    cls = gl.squeeze(-1).long().gather(1, idx.long())[fg]
    wh = (gb[..., 2:] - gb[..., :2]).prod(-1).sqrt().gather(1, idx.long())[fg]
    wf = w[fg]
    per_cls = [wf[cls == c].mean().item() if (cls == c).any() else float("nan") for c in range(3)]
    mid = wh.median()
    small, large = wf[wh < mid].mean().item(), wf[wh > mid].mean().item()
    plain_avg = wf.mean().item()
    print(f"2) {name}: pos anchors {int(fg.sum())}, sum(m*w)={lhs:.4f} sum(m)={rhs:.4f}, mean w={plain_avg:.3f}, "
          f"range {wf.min().item():.3f}-{wf.max().item():.3f}")
    print(f"   mean w per class {[round(x, 3) for x in per_cls]}, below median size {small:.3f}, above median {large:.3f}")
    assert small > large

# class-only: erosion must be weighted above the other classes on anchors of the same batch
crit = criterion(dict(cls_beta=1.0, size_gamma=0.0, class_counts=counts))
gl = torch.tensor([[[0.0], [1.0], [2.0]]], device=device)
gb = torch.tensor([[[0, 0, 20, 20], [40, 40, 60, 60], [80, 80, 100, 100]]], dtype=torch.float32, device=device)
idx = torch.tensor([[0, 0, 1, 1, 2, 2]], device=device)
fg = torch.ones(1, 6, dtype=torch.bool, device=device)
ts = torch.ones(1, 6, 3, device=device) / 3
w = crit.one2many.anchor_weights(gl, gb, idx, fg, ts)[0]
print("3) class-only toy weights:", [round(x, 3) for x in w.tolist()])
assert w[0] > w[4] > w[2] and abs(w.mean().item() - 1) < 1e-6
crit = criterion(dict(cls_beta=0.0, size_gamma=0.5, class_counts=counts))
gb = torch.tensor([[[0, 0, 8, 8], [0, 0, 32, 32], [0, 0, 256, 256]]], dtype=torch.float32, device=device)
w = crit.one2many.anchor_weights(gl, gb, idx, fg, ts)[0]
print("   size-only toy weights (8, 32, 256 px):", [round(x, 3) for x in w.tolist()])
assert w[0] > w[2] > w[4] and abs(w.mean().item() - 1) < 1e-6
print("ALL CHECKS PASSED")
