"""Single-GPU YOLO26s experiment. Epoch and crop travel together through worker prefetch."""
import json
import random
from pathlib import Path

import numpy as np

from blade.crop_aug import ScaleCropYOLODataset, enable_crop, positive_window, short_side, to_int_window, window_labels
from ultralytics.models.yolo.detect import DetectionTrainer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "ultralytics"
DATA = Path("/home/cw0032/thesis/datasets/blade_defect_det")
RUNS = HERE / "runs"
N, Q, SIZE, EPOCHS = 459, 115, 1024, 200
GROUPS = {
    "a1": ("fixed", None),
    "a2": ("random", None),
    "a3": ("scale", (8, 32)),
    "a4": ("feasible", (8, 32)),
    "a5": ("feasible", (16, 32)),
}
AUG = dict(mosaic=0.0, close_mosaic=0, scale=0.0, translate=0.0, mixup=0.0, cutmix=0.0,
           copy_paste=0.0, multi_scale=0.0, degrees=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5)


def proposal(ds, i, group, rng):
    polys = ds.obb[i]
    if not len(polys):
        return
    k = rng.randrange(len(polys))
    p = polys[k]
    h, w = ds.labels[i]["shape"]
    mode, target = GROUPS[group]
    limit = 0.95 * max(w, h)
    span = np.ptp(p, axis=0).max() / 0.9
    if mode == "fixed" and (span > SIZE or limit < SIZE):
        return
    if mode == "feasible":
        numerator = short_side(p) * SIZE
        low = max(target[0], numerator / limit)
        high = min(target[1], numerator / max(SIZE / 2, span))
        if low >= high:
            return
        target, mode = (low, high), "scale"
    win, info = positive_window(polys, k, w, h, SIZE, mode, rng, t_range=target)
    if win is None:
        return
    x, y, right, bottom = to_int_window(win, w, h)
    if mode == "fixed":
        x, y = round(win[0]), round(win[1])
        right, bottom = min(x + SIZE, w), min(y + SIZE, h)
    win = (x, y, right, bottom)
    cw, ch = right - x, bottom - y
    if max(cw, ch) > limit:
        return
    ids, boxes, _, cut = window_labels(polys, win)
    if k not in ids or cut.any():
        return
    gain = SIZE / max(cw, ch)
    scale = np.array([round(cw * gain) / cw, round(ch * gain) / ch])
    # Keep every included HBB through RandomPerspective.box_candidates (identity + centering).
    wh = (boxes[:, 2:] - boxes[:, :2]) * scale
    if wh.min() <= 2.01 or (wh.max(1) / wh.min(1)).max() >= 99.9:
        return
    actual = short_side(p * scale)
    if GROUPS[group][0] == "feasible" and not GROUPS[group][1][0] <= actual <= GROUPS[group][1][1]:
        return
    return dict(k=k, win=win, cls=int(ds.labels[i]["cls"][k, 0]), n=len(ids),
                short_before=short_side(p) * SIZE / max(w, h), short_after=actual, t=info["t"])


def plan(ds, group, epoch):
    if len(ds.labels) != N or ds.imgsz != SIZE:
        raise ValueError("Unexpected dataset or resolution")
    rng = random.Random(f"blade-v2:{group}:{epoch}")
    picks = {}
    for i in rng.sample(range(N), N):
        item = proposal(ds, i, group, rng)
        if item is not None:
            picks[i] = item
            if len(picks) == Q:
                return picks
    raise RuntimeError(f"{group} epoch {epoch + 1}: only {len(picks)} successful crops")


class QuotaSampler:
    def __init__(self, sampler, ds, group):
        self.base, self.ds, self.group = sampler, ds, group
        self.epoch = 0

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        epoch = self.epoch
        picks = plan(self.ds, self.group, epoch)
        for i in self.base:
            yield epoch, i, picks.get(i)


class QuotaDataset(ScaleCropYOLODataset):
    def __getitem__(self, key):
        epoch, i, item = key
        if item is None:
            sample = self.transforms(self.get_image_and_label(i))
        else:
            x, y, r, b = item["win"]
            label = self.crop_label(i, item["win"])
            if label["ori_shape"] != (b - y, r - x):
                raise RuntimeError(f"Unexpected crop fallback: {self.im_files[i]}")
            rh, rw = label["resized_shape"]
            sample = self.transforms(label)
            # Validate the designated anchor after centering and possible horizontal flip.
            p = (self.obb[i][item["k"]] - (x, y)) * (rw / (r - x), rh / (b - y))
            center = (p.min(0) + p.max(0) + SIZE - (rw, rh)) / 2
            expected = np.r_[center, np.ptp(p, axis=0)]
            flipped = expected.copy()
            flipped[0] = SIZE - flipped[0]
            boxes = sample["bboxes"].numpy() * SIZE
            classes = sample["cls"].numpy().reshape(-1)
            match = np.minimum(abs(boxes - expected).max(1), abs(boxes - flipped).max(1)) < 0.02
            if len(boxes) != item["n"] or not np.any(match & (classes == item["cls"])):
                raise RuntimeError(f"Transformed label mismatch: {self.im_files[i]}, {item}")
        sample["audit"] = (epoch, i, item)
        return sample


class QuotaTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", lambda trainer: trainer.seen.clear())
        self.add_callback("on_train_epoch_end", lambda trainer: trainer.audit_epoch())
        self.seen = {}

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode == "train":
            if rank != -1 or loader.drop_last or batch_size != 8:
                raise RuntimeError("This experiment requires a single GPU, batch=8, drop_last=False")
            ds = enable_crop(loader.dataset, mode="none", p_crop=0, neg=0)
            ds.__class__ = QuotaDataset
            batches = loader.batch_sampler.sampler
            batches.sampler = QuotaSampler(batches.sampler, ds, self.args.name)
            batches.sampler.set_epoch(self.start_epoch)
        return loader

    def preprocess_batch(self, batch):
        for epoch, i, item in batch.pop("audit"):
            if epoch != self.epoch or i in self.seen:
                raise RuntimeError(f"Stale or repeated sample: {epoch}, {self.epoch}, {i}")
            self.seen[i] = item
        return super().preprocess_batch(batch)

    def audit_epoch(self):
        ds = self.train_loader.dataset
        crops = [dict(image=Path(ds.im_files[i]).name, **v) for i, v in self.seen.items() if v is not None]
        if len(self.seen) != N or len(crops) != Q:
            raise RuntimeError(f"Invalid epoch counts: {len(self.seen)} samples, {len(crops)} crops")
        record = dict(epoch=self.epoch + 1, unique_images=N, positive=Q, full=N-Q, negative_crops=0, crops=crops)
        with (self.save_dir / "crop_audit.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(f"Quota verified epoch {self.epoch + 1}: {len(crops)} positive crops, {N-Q} full, {N} unique", flush=True)
