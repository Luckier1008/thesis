"""Chapter 3, step 5: Ultralytics INT8 quantization-aware training from the chapter-2 E0.3 weights.

Q1  native `train(quantize=8)`: prepare_qat inserts ModelOpt fake-quant on every Conv/Linear, max-calibrates from 8
    training batches and freezes the ranges; training then adapts the weights. Nothing in Ultralytics is changed.
Q1p as Q1, but right after prepare_qat the activation ranges are re-derived from a 99.99th-percentile histogram
    (ptq_modelopt.recalibrate_acts, chosen by the step-4 scan). The ranges are buffers and stay fixed, so Q1p starts
    from P2p exactly as Q1 starts from P2.
FT  control: the identical fine-tuning recipe in FP32 without fake quantization, to separate the effect of 20 more
    epochs from the effect of quantization-aware training. Not exported here; scored by ft_check.py.

Fine-tuning recipe (short, low learning rate, so QAT adapts to quantization noise rather than relearning): 20 epochs,
AdamW lr0 1e-4 (chapter 2: 1.429e-3) decaying linearly to 1e-5, no warmup, no mosaic, FP32 (amp off, the fake-quant
ops run in float). The remaining augmentation is chapter 2's. Train split only for training and calibration; val
selects the best epoch, as in chapters 1-2.

Each run then exports the best checkpoint as a Q/DQ TensorRT engine (builder level 1, see trt_level.py) and scores it
with quant_eval.py. Finished stages are skipped, so the command can be rerun after an interruption.

Usage: python blade/train_qat.py --variant Q1 --seeds 0 1 2
       python blade/train_qat.py --variant Q1p --seeds 0 1 2
"""

import argparse
import subprocess
import sys
from pathlib import Path

import ptq_modelopt as pm
import trt_level
import ultralytics.engine.trainer as trainer_module
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

QAT = dict(
    epochs=20,
    optimizer="AdamW",
    lr0=1e-4,
    lrf=0.1,
    warmup_epochs=0,
    amp=False,
    deterministic=True,
    patience=100,
    plots=False,
)


def percentile_prepare_qat(prepare):
    """Wrap Ultralytics' prepare_qat so the activation ranges come from a percentile histogram (Q1p)."""

    def wrapped(model, dataloader, preprocess, batches=8):
        model = prepare(model, dataloader, preprocess, batches)
        n = pm.recalibrate_acts(model, dataloader, preprocess, "percentile", batches, 99.99)
        print(f"Q1p: recalibrated {n} activation quantizers (percentile 99.99, {batches} batches)", flush=True)
        return model

    return wrapped


def run_dir(variant, seed, epochs):
    """Runs with a non-default epoch count (smoke tests, ablations) get their own folder."""
    return pm.QOUT / variant / (f"s{seed}" if epochs == QAT["epochs"] else f"e{epochs}_s{seed}")


def train(variant, seed, epochs):
    run = run_dir(variant, seed, epochs)
    best = run / "weights" / "best.pt"
    if best.exists() and (run / "results.csv").exists() and len((run / "results.csv").read_text().splitlines()) > epochs:
        return best
    if variant == "Q1p":
        trainer_module.prepare_qat = percentile_prepare_qat(trainer_module.prepare_qat)
    start = pm.QOUT / "weights" / f"E03_s{seed}.pt"
    args = dict(pm.QAT_ARGS, **dict(QAT, epochs=epochs), model=str(start), quantize=None if variant == "FT" else 8, seed=seed,
                project=str(run.parent), name=run.name, exist_ok=True)
    trainer = DetectionTrainer(overrides=args)
    # The TensorBoard callback traces the model with torch.jit.trace at train start to draw its graph, which
    # segfaults on ModelOpt fake-quant modules (torch 2.11); results.csv keeps the full training curve anyway.
    for event, fns in trainer.callbacks.items():
        trainer.callbacks[event] = [f for f in fns if "tensorboard" not in f.__module__]
    trainer.train()
    return best


def export(best, level):
    engine = best.with_suffix(".engine")
    if not engine.exists():
        trt_level.pin(level)
        y = YOLO(str(best))
        n_q = sum(type(m).__name__ == "TensorQuantizer" and m.is_enabled for m in y.model.modules())
        print(f"{best}: {n_q} enabled quantizers", flush=True)
        assert n_q > 0, "checkpoint lost its fake quantization"
        y.export(format="engine", quantize=8, imgsz=1024, batch=1, dynamic=False, device=0)
    return engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("Q1", "Q1p", "FT"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=QAT["epochs"])
    p.add_argument("--level", type=int, default=1, help="TensorRT builder optimization level, see trt_level.py")
    p.add_argument("--stage", choices=("train", "export", "all"), default="all")
    a = p.parse_args()
    for s in a.seeds:
        if a.stage == "train":
            train(a.variant, s, a.epochs)
            continue
        # Train in a child process so export and evaluation start from a clean ModelOpt/TensorRT state
        best = run_dir(a.variant, s, a.epochs) / "weights" / "best.pt"
        me = [sys.executable, __file__, "--variant", a.variant, "--seeds", str(s), "--epochs", str(a.epochs)]
        if a.stage == "all":
            subprocess.run([*me, "--stage", "train"], check=True)
        if a.variant == "FT":
            continue
        engine = export(best, a.level)
        name = f"{a.variant}_s{s}" if a.epochs == QAT["epochs"] else f"{a.variant}_e{a.epochs}_s{s}"
        subprocess.run([sys.executable, str(Path(__file__).with_name("quant_eval.py")), str(engine), "--name", name,
                        "--ref", f"kd_joint_w0.3_s{s}"], check=True)


if __name__ == "__main__":
    main()
