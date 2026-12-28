"""Chapter 3, P2: ModelOpt PTQ with exactly the quantizer placement and calibration of Ultralytics QAT.

`train(quantize=8)` calls `prepare_qat` before the first epoch: ModelOpt INT8_DEFAULT_CFG on every Conv/Linear (input
and weight), calibrated once from 8 training batches drawn through the trainer's own dataloader and preprocessing, head
output convolutions left in float. P2 runs that same call and exports without any training, so it is "QAT at epoch 0"
and the gap P2 -> Q1 is the effect of training alone. HFP's DCT projection, the SDP/C2PSA attention core (softmax,
SDPA matmuls) and gating multiplies carry no quantizers and run in FP16 in TensorRT.

The calibration loader uses mosaic=0, as Q1 does, so both start from identical ranges.

Usage: python blade/ptq_modelopt.py --seeds 0 1 2
       python blade/ptq_modelopt.py --calib percentile --tag P2p   # histogram-percentile activation ranges
"""

import argparse
import shutil

import torch
import trt_level
from run_kd import OUT
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import init_seeds, prepare_qat

QOUT = OUT / "quant"
DATA = "/home/cw0032/thesis/datasets/blade_defect_det/data.yaml"
# Training-time settings shared with Q1 (QAT) so the calibration batches match; augmentation as in chapter 2 but no mosaic
QAT_ARGS = dict(data=DATA, imgsz=1024, batch=8, mosaic=0.0, close_mosaic=0, workers=4, device=0)


def recalibrate_acts(model, loader, preprocess, method, batches=8, percentile=99.99):
    """Replace the max-calibrated activation ranges of enabled input quantizers with histogram-based ones.

    Ultralytics' prepare_qat calibrates every quantizer with ModelOpt's max calibrator. Weight ranges stay per-channel
    max (weights cost almost nothing, see quant_sensitivity.py); activation ranges are re-derived from a histogram with
    `method` in {'entropy', 'mse', 'percentile'}, over `batches` training batches in eval mode.
    """
    from modelopt.torch.quantization.calib import HistogramCalibrator

    acts = [q for n, q in model.named_modules()
            if type(q).__name__ == "TensorQuantizer" and q.is_enabled and n.endswith("input_quantizer")]
    for q in acts:
        q._calibrator = HistogramCalibrator(num_bits=q.num_bits, axis=None, unsigned=q.unsigned)
        q.disable_quant()
        q.enable_calib()
    training = model.training
    model.eval()
    with torch.no_grad():
        for batch, _ in zip(loader, range(batches)):
            model(preprocess(batch))
    kw = dict(percentile=percentile) if method == "percentile" else {}
    for q in acts:
        q.load_calib_amax(method, **kw)
        q.disable_calib()
        q.enable_quant()
    model.train(training)
    return len(acts)


def calibrated(pt, seed, act_calib="max", batches=8, percentile=99.99):
    """Return the model after Ultralytics' QAT preparation (fake-quant inserted and calibrated), untrained.

    act_calib != 'max' re-derives the activation ranges afterwards, see recalibrate_acts.
    """
    init_seeds(seed, deterministic=True)
    model = YOLO(str(pt)).model.float().to("cuda")
    trainer = DetectionTrainer(overrides=dict(model=str(pt), quantize=8, seed=seed, project=str(QOUT / "P2" / "tmp"),
                                              name=f"s{seed}", exist_ok=True, **QAT_ARGS))
    trainer.model = model  # stride for the dataset, as in _setup_train
    saved_args = model.args
    trainer.set_model_attributes()  # the calibration forward takes batch dicts and builds the loss from model.args
    loader = trainer.get_dataloader(trainer.data["train"], batch_size=QAT_ARGS["batch"], rank=-1, mode="train")
    model.train()
    model = prepare_qat(model, loader, trainer.preprocess_batch)
    if act_calib != "max":
        n = recalibrate_acts(model, loader, trainer.preprocess_batch, act_calib, batches, percentile)
        print(f"recalibrated {n} activation quantizers with {act_calib} over {batches} batches", flush=True)
    model.eval()
    model.args = saved_args  # checkpoint args for export metadata
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--level", type=int, default=1, help="TensorRT builder optimization level, see trt_level.py")
    p.add_argument("--calib", default="max", help="activation calibration after prepare_qat, see recalibrate_acts")
    p.add_argument("--pct", type=float, default=99.99)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--tag", default="P2", help="output folder under runs/quant, e.g. P2p for percentile activations")
    a = p.parse_args()
    trt_level.pin(a.level)
    folder = QOUT / a.tag
    folder.mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        pt = folder / f"E03_s{s}.pt"
        shutil.copy(QOUT / "weights" / f"E03_s{s}.pt", pt)
        y = YOLO(str(pt))
        y.model = calibrated(pt, s, a.calib, a.batches, a.pct)
        n_q = sum(type(m).__name__ == "TensorQuantizer" and m.is_enabled for m in y.model.modules())
        print(f"{a.tag} s{s}: {n_q} enabled quantizers", flush=True)
        with torch.no_grad():
            f = y.export(format="engine", quantize=8, imgsz=1024, batch=1, dynamic=False, device=0)
        print(a.tag, "engine", s, f, flush=True)


if __name__ == "__main__":
    main()
