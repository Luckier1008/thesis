"""Preflight on the real cached train labels and decoded images, without fitting a model."""
import sys
from collections import Counter

from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from quota import AUG, DATA, EPOCHS, GROUPS, N, Q, SIZE, QuotaDataset, enable_crop, plan

data = check_det_dataset(str(DATA / 'data.yaml'))
cfg = get_cfg(overrides=dict(imgsz=SIZE, batch=8, **AUG))
ds = build_yolo_dataset(cfg, data['train'], 8, data, mode='train')
enable_crop(ds, mode='none', p_crop=0, neg=0)
ds.__class__ = QuotaDataset
for group in sys.argv[1:] or GROUPS:
    counts = Counter()
    for epoch in range(EPOCHS):
        picks = plan(ds, group, epoch)
        counts.update(picks.keys())
        if epoch == 0:
            for i, item in picks.items():
                ds[(epoch, i, item)]
    assert sum(counts.values()) == Q * EPOCHS
    print(group, '200 plans passed, epoch 1 decoded and transformed;', len(counts), 'unique sources out of', N,
          'total crops', sum(counts.values()), flush=True)
