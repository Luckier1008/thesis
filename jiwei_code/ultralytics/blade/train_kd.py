"""Single-GPU training of a paired blade distillation experiment. See run_kd.py for the full queue."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.distill_model import BladeDistillationModel
from ultralytics.nn.modules import HFP, SDP
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import init_seeds, intersect_dicts

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(os.environ.get("BLADE_SOURCE", "/home/cw0032/thesis"))
DS = SOURCE / "datasets/blade_defect_det"
OUTPUT = ROOT / "runs"
RT = Path("opensource/RT-DETR/rtdetrv2_pytorch")
CFG = ROOT / RT / "configs/rtdetrv2/rtdetrv2_r18vd_blade_r3.yml"
TEACHER = SOURCE / RT / "output/blade_r3/rtdetrv2_r18vd/best.pth"
INIT = SOURCE / "jiwei_code/ultralytics/yolo26s.pt"
MODES = ("base", "spatial", "joint", "low", "high")
LABELS = dict(base="A", spatial="B", low="C", high="D", joint="E")
REWEIGHT = ("none", "cls", "size", "both")
STUDENTS = {"hsfpn": "yolo26s-hsfpn-lfm.yaml", "yolo26s": "yolo26s.yaml"}  # self-designed / original YOLO26s
TRAIN_COUNTS = (162, 292, 257)  # leading_edge_erosion, coating_detachment, crack


def class_counts(labels=DS / "labels/train"):
    """Ground-truth boxes per class in the training labels."""
    counts = [0] * len(TRAIN_COUNTS)
    for f in sorted(labels.glob("*.txt")):
        for line in f.read_text().splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    assert tuple(counts) == TRAIN_COUNTS, counts
    return counts


def loss_weighting(a):
    """Instance-weighting settings stored on the student; None keeps the original detection loss."""
    if a.reweight == "none":
        return None
    return dict(
        cls_beta=a.cls_beta if a.reweight in ("cls", "both") else 0.0,
        size_gamma=a.size_gamma if a.reweight in ("size", "both") else 0.0,
        class_counts=class_counts(),
        size_ref=32.0,
        size_clip=(0.5, 2.0),
    )


def digest(module):
    h = hashlib.sha256()
    for key, v in module.state_dict().items():
        h.update(key.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_teacher(path, names):
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(CFG), resume=str(path))
    assert cfg.yaml_cfg["num_classes"] == len(names) == 3
    assert not cfg.yaml_cfg["remap_mscoco_category"]
    for split, count, boxes in (("train", 459, 711), ("val", 166, 353)):
        ann = Path(cfg.yaml_cfg[f"{split}_dataloader"]["dataset"]["ann_file"])
        assert ann.resolve() == (DS / f"annotations/instances_{split}.json").resolve()
        gt = json.loads(ann.read_text())
        assert {x["id"]: x["name"] for x in gt["categories"]} == names
        assert len(gt["images"]) == count and len(gt["annotations"]) == boxes
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ema = (ck.get("ema") or {}).get("module")
    teacher = cfg.model
    teacher.load_state_dict(ema if ema is not None else ck["model"], strict=True)
    print("Teacher:", path, "EMA" if ema is not None else "model", "strict load passed")
    return nn.Sequential(teacher.backbone, teacher.encoder).eval().requires_grad_(False)


def initialize(student):
    """Same order-based HFP/SDP skip and shape match as blade/train_r3.py."""
    src = load_checkpoint(str(INIT))[0].float()
    keep = [i for i, m in enumerate(student.model) if not isinstance(m, (HFP, SDP))]
    mapping = {}
    for j, (i, m) in enumerate(zip(keep, src.model)):
        if student.model[i].type != m.type:
            break
        mapping[j] = i
    state = {}
    for k, value in src.state_dict().items():
        _, j, rest = k.split(".", 2)
        if int(j) in mapping:
            state[f"model.{mapping[int(j)]}.{rest}"] = value
    state = intersect_dicts(state, student.state_dict())
    assert len(state) > 100 and mapping[0] == 0
    student.load_state_dict(state, strict=False)
    print("COCO transfer:", len(state), "tensors")


class BladeTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose=False)
        if not self.resume:
            initialize(model)
        weighting = loss_weighting(self.experiment)
        if weighting is not None:
            model.loss_weighting = weighting
            print("Loss weighting:", weighting)
        return model

    def build_distiller(self, student_model, teacher_model=None):
        # Local RNG changes (teacher construction, projector init) must not change the first minibatch.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7100 + self.args.seed)
            teacher = load_teacher(self.args.distill_model, self.data["names"])
            return BladeDistillationModel(student_model, teacher, self.experiment.mode, self.experiment.high_weight)

    def _build_train_pipeline(self):
        if self.batch_size != self.experiment.batch:
            raise torch.cuda.OutOfMemoryError("Refusing automatic batch reduction in a paired experiment")
        if not self.resume:
            init_seeds(self.args.seed, deterministic=self.args.deterministic)
            student = getattr(self.model, "student_model", self.model)
            hashes = {"student": digest(student)}
            if hasattr(self.model, "projector"):
                hashes["projector"] = digest(self.model.projector)
            (self.save_dir / "initial.json").write_text(json.dumps(hashes, indent=2))
        super()._build_train_pipeline()

    def preprocess_batch(self, batch):
        if not getattr(self, "_seen_batch", False):
            self._seen_batch = True
            if not self.resume:
                h = hashlib.sha256()
                for key in ("img", "batch_idx", "cls", "bboxes"):
                    h.update(batch[key].numpy().tobytes())
                initial = self.save_dir / "initial.json"
                hashes = json.loads(initial.read_text())
                hashes["batch"] = h.hexdigest()
                initial.write_text(json.dumps(hashes, indent=2))
                print("Initial hashes", hashes)
                for name in ("base", "spatial"):
                    reference = self.save_dir.parent / f"kd_{name}_s{self.args.seed}/initial.json"
                    if reference.exists():
                        other = json.loads(reference.read_text())
                        for k in hashes.keys() & other.keys():
                            assert hashes[k] == other[k], f"Unpaired {k} vs {reference}"
        return super().preprocess_batch(batch)

    def save_metrics(self, metrics):
        # Validation runs student-only. Avoid publishing artificial zero KD validation losses.
        metrics = {k: v for k, v in metrics.items() if not k.startswith(("val/p3_", "val/p4_", "val/dis_loss"))}
        metrics["peak_alloc_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        metrics["peak_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise FloatingPointError(metrics)
        super().save_metrics(metrics)
        print(f"epoch={self.epoch + 1} peak={metrics['peak_alloc_GiB']:.2f} GiB", flush=True)

    def save_model(self):
        # An interrupted write must not destroy the last usable checkpoint.
        old_last, old_best = self.last, self.best
        self.last, self.best = (path.with_suffix(".writing.pt") for path in (old_last, old_best))
        try:
            saved = super().save_model()
            if saved:
                if self.best_fitness == self.fitness:
                    self.best.replace(old_best)
                self.last.replace(old_last)
            return saved
        finally:
            self.last, self.best = old_last, old_best


def train(a):
    name = f"kd_{a.mode}_s{a.seed}"
    if a.high_weight != 0.5:
        if a.mode != "joint":
            raise ValueError("High-weight sweep requires joint mode")
        name = f"kd_joint_w{a.high_weight:.1f}_s{a.seed}"
    group = None
    if a.student != "hsfpn":
        weight = f"{a.high_weight:g}" if a.mode == "joint" else ""
        group = f"Y26-{LABELS[a.mode]}{weight}"
    if a.reweight != "none":
        name = name.replace(f"_s{a.seed}", f"_{a.reweight}_s{a.seed}")
        weight = f"{a.high_weight:g}" if a.mode == "joint" else ""
        group = f"{group or LABELS[a.mode] + weight}+{a.reweight}"
    folder = a.output / name
    last = folder / "weights/last.pt"
    if a.resume and not last.is_file():
        raise FileNotFoundError(last)
    if not a.resume and (last.exists() or (folder / "results.csv").exists()):
        raise FileExistsError(f"Use --resume or a new --output: {folder}")
    args = dict(
        model=STUDENTS[a.student],
        data=str(a.data),
        project=str(a.output),
        name=name,
        exist_ok=True,
        pretrained=False,
        imgsz=1024,
        batch=a.batch,
        epochs=a.epochs,
        workers=a.workers,
        optimizer="AdamW",
        lr0=0.001429,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.0,
        nbs=64,
        seed=a.seed,
        deterministic=False,
        patience=0,
        cos_lr=False,
        amp=True,
        plots=False,
        cache="ram",
        device=0,
        rect=False,
        multi_scale=0.0,
        mosaic=1.0,
        close_mosaic=min(a.epochs - 1, 10),
        mixup=0.0,
        cutmix=0.0,
        fliplr=0.5,
        translate=0.1,
        scale=0.5,
        dis=0.1,
        distill_model=str(a.teacher) if a.mode != "base" else None,
        resume=str(last) if a.resume else False,
    )
    BladeTrainer.experiment = a  # get_model runs inside the trainer constructor on resume
    trainer = BladeTrainer(overrides=args)
    assert trainer.args.epochs == a.epochs and trainer.args.seed == a.seed and trainer.save_dir == folder
    trainer.add_callback("on_train_epoch_start", lambda tr: torch.cuda.reset_peak_memory_stats())

    def ready(tr):
        assert tr.amp and tr.batch_size == a.batch
        print("Ready:", tr.start_epoch, "of", tr.epochs, "batch", tr.batch_size, "AMP", tr.amp, flush=True)

    trainer.add_callback("on_train_start", ready)
    if a.stop_after:

        def stop(tr):
            if tr.epoch + 1 == a.stop_after:
                raise SystemExit(75)  # simulate interruption after a complete checkpoint

        trainer.add_callback("on_model_save", stop)
    trainer.train()
    assert trainer.epoch + 1 == a.epochs
    (folder / "trained.json").write_text(
        json.dumps({"mode": a.mode, "high_weight": a.high_weight, "epochs": a.epochs, "seed": a.seed, "batch": a.batch,
                    "reweight": a.reweight, "cls_beta": a.cls_beta, "size_gamma": a.size_gamma, "group": group,
                    "student": a.student,
                    "end": time.time()})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--high-weight", type=float, choices=(0.1, 0.2, 0.3, 0.5), default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reweight", choices=REWEIGHT, default="none", help="instance weighting of the detection loss")
    parser.add_argument("--cls-beta", type=float, default=1.0, help="power of inverse class frequency")
    parser.add_argument("--size-gamma", type=float, default=0.5, help="power of inverse box size")
    parser.add_argument("--student", choices=STUDENTS, default="hsfpn", help="student architecture")
    parser.add_argument("--data", type=Path, default=DS / "data.yaml")
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), default=OUTPUT)
    parser.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)
    train(parser.parse_args())
