"""Defect scale-aware random multi-scale cropping for blade_defect_det (online, train split only).

Large source images (up to 6000 px) are shrunk 5x or more to the 1024 training size, so thin defects fall below the
P3 stride. With probability ``p_crop`` an image is replaced by a label-guided window cut from the full-resolution source
and resized so its long side is ``imgsz`` (upsampling at most ``max_up``):

- ``fixed``:  window side 1024 source px
- ``random``: window side log-uniform in [imgsz / max_up, long side of the image], independent of the defect
- ``scale``:  window side s * imgsz / t, s = short side of the anchor defect's rotated box, t ~ logU[t_lo, t_hi] the
  short side it should have in the network input (8 = the P3 stride, 32 = four strides)

In every mode the anchor defect (one of the image's boxes, uniformly) lies fully inside the window at a uniformly random
position, of up to ``tries`` placements the one cutting the fewest other defects is kept, and every defect the window
touches keeps a label: its rotated box is clipped to the window and the clipped polygon's enclosing box is the label
(the dataset's HBB is the rotated box's enclosing box, so this matches). Ultralytics' Instances.crop is not used because
it drops boxes keeping less than 10% of their area, which would leave unlabelled defect pixels in the crop.
With probability ``neg`` a crop is a negative window that touches no rotated box (grown by ``neg_gap`` px).
"""
import math, os, random
from pathlib import Path

import cv2
import numpy as np

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER


# ---------------------------------------------------------------- geometry (pure functions, source pixels)
def clip_poly(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clip of a polygon (n, 2) to the rectangle [x0, x1] x [y0, y1]; empty (0, 2) if disjoint."""
    pts = [tuple(p) for p in poly]
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not pts:
            break
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            cin = cur[axis] >= bound if keep_ge else cur[axis] <= bound
            pin = prev[axis] >= bound if keep_ge else prev[axis] <= bound
            if cin != pin:  # edge crosses the boundary
                t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                out.append(tuple(prev[k] + t * (cur[k] - prev[k]) for k in (0, 1)))
            if cin:
                out.append(cur)
        pts = out
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def window_labels(polys, win):
    """Labels of all rotated boxes a window touches: (keep index, xyxy in window px, visible fraction, cut flag)."""
    x0, y0, x1, y1 = win
    idx, boxes, frac, cut = [], [], [], []
    for j, p in enumerate(polys):
        lo, hi = p.min(0), p.max(0)
        if hi[0] <= x0 or lo[0] >= x1 or hi[1] <= y0 or lo[1] >= y1:
            continue
        inside = lo[0] >= x0 and lo[1] >= y0 and hi[0] <= x1 and hi[1] <= y1
        q = p if inside else clip_poly(p, x0, y0, x1, y1)
        if len(q) == 0:
            continue
        a, b = q.min(0), q.max(0)
        if b[0] - a[0] <= 0 or b[1] - a[1] <= 0:
            continue
        area = (hi - lo).prod()
        idx.append(j)
        boxes.append([a[0] - x0, a[1] - y0, b[0] - x0, b[1] - y0])
        frac.append(1.0 if inside else float((b - a).prod() / area) if area > 0 else 1.0)
        cut.append(not inside)
    return np.array(idx, int), np.array(boxes, np.float64).reshape(-1, 4), np.array(frac), np.array(cut, bool)


def n_cut(polys, win):
    """Number of rotated boxes that a window cuts (touches without containing)."""
    x0, y0, x1, y1 = win
    n = 0
    for p in polys:
        lo, hi = p.min(0), p.max(0)
        if hi[0] <= x0 or lo[0] >= x1 or hi[1] <= y0 or lo[1] >= y1:
            continue
        if lo[0] >= x0 and lo[1] >= y0 and hi[0] <= x1 and hi[1] <= y1:
            continue
        n += len(clip_poly(p, x0, y0, x1, y1)) > 0
    return n


def short_side(poly):
    """Short side of a rotated box given as 4 corners."""
    e = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    return float(min(e[0], e[1]))


def log_uniform(lo, hi, rng):
    return math.exp(rng.uniform(math.log(lo), math.log(hi))) if hi > lo else lo


def window_side(mode, poly, W, H, imgsz, rng, max_up=2.0, t_range=(8.0, 32.0)):
    """Raw window side (source px) of a positive crop before the fit-the-defect constraint; also returns target t."""
    if mode == "fixed":
        return 1024.0, None
    if mode == "random":
        return log_uniform(imgsz / max_up, max(W, H), rng), None
    if mode == "scale":
        t = log_uniform(*t_range, rng)
        return short_side(poly) * imgsz / t, t
    raise ValueError(mode)


def positive_window(polys, k, W, H, imgsz, mode, rng, max_up=2.0, margin=0.05, tries=10, t_range=(8.0, 32.0)):
    """Window (x0, y0, x1, y1) around rotated box k, or None for the full image; plus a small info dict."""
    p = polys[k]
    lo, hi = p.min(0), p.max(0)
    bw, bh = hi - lo
    C, t = window_side(mode, p, W, H, imgsz, rng, max_up, t_range)
    raw = C
    C = max(C, imgsz / max_up, max(bw, bh) / (1 - 2 * margin))  # upsample at most max_up, fit the defect + margin
    info = {"t": t, "C_raw": raw, "C": C, "clamped": C > raw * (1 + 1e-9)}
    if C >= max(W, H):
        return None, info
    cw, ch = min(C, W), min(C, H)
    best, best_cut = None, None
    for _ in range(tries):
        xy = []
        for a, b, size, S, cs in ((lo[0], hi[0], bw, W, cw), (lo[1], hi[1], bh, H, ch)):
            m = max(0.0, min(margin * C, (cs - size) / 2))
            lo_, hi_ = max(b + m - cs, 0.0), min(a - m, S - cs)
            if lo_ > hi_:  # margin does not fit inside the image: centre it as far as allowed
                lo_ = hi_ = min(max((a + b - cs) / 2, 0.0), S - cs)
            xy.append(rng.uniform(lo_, hi_))
        win = (xy[0], xy[1], xy[0] + cw, xy[1] + ch)
        c = n_cut([q for j, q in enumerate(polys) if j != k], win)
        if best_cut is None or c < best_cut:
            best, best_cut = win, c
        if c == 0:
            break
    info["n_cut"] = best_cut
    return best, info


def negative_window(polys, W, H, imgsz, rng, max_up=2.0, gap=8.0, tries=20):
    """Window touching no rotated box (grown by gap px), or None if none was found."""
    for _ in range(tries):
        C = log_uniform(imgsz / max_up, max(W, H), rng)
        cw, ch = min(C, W), min(C, H)
        if cw >= W and ch >= H and len(polys):
            continue
        x0, y0 = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
        g = (x0 - gap, y0 - gap, x0 + cw + gap, y0 + ch + gap)
        if all(len(clip_poly(p, *g)) == 0 for p in polys):
            return (x0, y0, x0 + cw, y0 + ch)
    return None


def to_int_window(win, W, H):
    x0, y0, x1, y1 = win
    x0, y0 = int(math.floor(max(x0, 0))), int(math.floor(max(y0, 0)))
    return x0, y0, int(math.ceil(min(x1, W))), int(math.ceil(min(y1, H)))


# ---------------------------------------------------------------- dataset
def load_obb(im_file, labels, cls, shape):
    """Rotated boxes (n, 4, 2) in source px, ordered like the cached HBB labels (matched by class and enclosing box)."""
    h, w = shape
    a, b = str(Path(im_file).with_suffix(".txt")).rsplit(f"{os.sep}images{os.sep}", 1)
    f = Path(f"{a}{os.sep}labels_obb{os.sep}{b}")
    o = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size else np.zeros((0, 9))
    polys = o[:, 1:].reshape(-1, 4, 2) * (w, h)
    if len(polys) != len(labels):
        raise ValueError(f"{f}: {len(polys)} rotated vs {len(labels)} axis-aligned boxes")
    if not len(polys):
        return polys
    hb = np.concatenate([polys.min(1), polys.max(1)], 1)
    xyxy = np.concatenate([labels[:, :2] - labels[:, 2:] / 2, labels[:, :2] + labels[:, 2:] / 2], 1) * (w, h, w, h)
    d = np.abs(xyxy[:, None] - hb[None]).max(2) + 1e9 * (cls[:, None] != o[None, :, 0])
    order = d.argmin(1)
    if len(set(order)) != len(order) or d[np.arange(len(d)), order].max() > 3:
        raise ValueError(f"{f}: rotated boxes do not match the axis-aligned labels")
    return polys[order]


class ScaleCropYOLODataset(YOLODataset):
    """YOLODataset (train split) with online scale-aware cropping; a built dataset is switched to it by enable_crop."""

    def get_image_and_label(self, index, full=False):
        rng = random
        if full or self.p_crop <= 0 or rng.random() >= self.p_crop:
            return super().get_image_and_label(index, full)
        lab = self.labels[index]
        polys = self.obb[index]
        H, W = lab["shape"]
        win = None
        if self.neg > 0 and rng.random() < self.neg:
            win = negative_window(polys, W, H, self.imgsz, rng, self.max_up, self.neg_gap)
        if win is None and len(polys):
            win, _ = positive_window(polys, rng.randrange(len(polys)), W, H, self.imgsz, self.crop_mode, rng,
                                     self.max_up, self.margin, self.tries, self.t_range)
        if win is None:
            return super().get_image_and_label(index, full)
        return self.crop_label(index, win)

    def crop_label(self, index, win):
        """Label dict for a source window, in the same form get_image_and_label returns."""
        lab = self.labels[index]
        if self.augment and self.cache != "ram":  # register like load_image: mosaic draws its partners from buffer
            self.buffer.append(index)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
        im = self._load_source(index)
        H, W = im.shape[:2]
        if (H, W) != tuple(lab["shape"]):  # unexpected orientation: fall back to the plain image
            return super().get_image_and_label(index)
        x0, y0, x1, y1 = to_int_window(win, W, H)
        im = im[y0:y1, x0:x1]
        ch, cw = im.shape[:2]
        r = min(self.imgsz / max(ch, cw), self.max_up)
        if r != 1:
            im = cv2.resize(im, (max(1, round(cw * r)), max(1, round(ch * r))), interpolation=cv2.INTER_LINEAR)
        if im.ndim == 2:
            im = im[..., None]
        idx, boxes, _, _ = window_labels(self.obb[index], (x0, y0, x1, y1))
        xywh = np.zeros((len(idx), 4), np.float32)
        if len(idx):
            xywh[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2 / cw
            xywh[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2 / ch
            xywh[:, 2] = (boxes[:, 2] - boxes[:, 0]) / cw
            xywh[:, 3] = (boxes[:, 3] - boxes[:, 1]) / ch
        label = {"im_file": lab["im_file"], "cls": lab["cls"][idx].copy().reshape(-1, 1), "bboxes": xywh.clip(0, 1),
                 "segments": [], "keypoints": None, "normalized": True, "bbox_format": "xywh",
                 "img": im, "ori_shape": (ch, cw), "resized_shape": im.shape[:2]}
        label["ratio_pad"] = (label["resized_shape"][0] / ch, label["resized_shape"][1] / cw)
        return self.update_labels_info(label)


def enable_crop(ds, mode, p_crop=0.5, neg=0.0, max_up=2.0, margin=0.05, tries=10, t_range=(8.0, 32.0), neg_gap=8.0):
    """Turn a built YOLODataset into a ScaleCropDataset in place."""
    assert type(ds) is YOLODataset, type(ds)
    ds.__class__ = ScaleCropYOLODataset
    ds.crop_mode, ds.p_crop, ds.neg, ds.max_up, ds.margin = mode, p_crop, neg, max_up, margin
    ds.tries, ds.t_range, ds.neg_gap = tries, tuple(t_range), neg_gap
    ds.obb = [load_obb(lb["im_file"], lb["bboxes"], lb["cls"].reshape(-1), lb["shape"]) for lb in ds.labels]
    LOGGER.info(f"Scale crop: mode={mode} p_crop={p_crop} neg={neg} max_up={max_up} t={t_range}, "
                f"{sum(len(o) for o in ds.obb)} rotated boxes")
    return ds


class CropTrainer(DetectionTrainer):
    """DetectionTrainer whose train set crops online; set CROP (dict of enable_crop kwargs) and FULL_LAST first."""

    CROP = None
    FULL_LAST = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.CROP and self.FULL_LAST:
            self.add_callback("on_train_epoch_start", self._full_image_tail)

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train" and self.CROP and self.CROP.get("mode", "none") != "none":
            enable_crop(ds, **self.CROP)
        return ds

    @staticmethod
    def _full_image_tail(trainer):
        ds = trainer.train_loader.dataset
        if trainer.epoch >= trainer.epochs - trainer.FULL_LAST and getattr(ds, "p_crop", 0) > 0:
            ds.p_crop = 0.0
            trainer.train_loader.reset()  # persistent workers keep their own dataset copy
            LOGGER.info(f"Scale crop off from epoch {trainer.epoch + 1}: full images for the last {trainer.FULL_LAST}")
