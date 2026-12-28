"""Chapter 3, P1: Ultralytics' built-in INT8 PTQ for TensorRT, run on TensorRT 10.

TensorRT 10 implicit INT8 calibration (IInt8Calibrator) fails to build on this Blackwell GPU (RTX 5070, sm_120) for
both the stock YOLO26s and our model ("Could not find any implementation for node ForeignNode[Quantize ...]"). So P1
uses the path Ultralytics takes for TensorRT 11: `modelopt_quantize_onnx` bakes INT8 Q/DQ into the ONNX graph with
ModelOpt's ONNX PTQ (Conv, MatMul and other supported ops, head outputs kept in float), calibrated on the training
images, then TensorRT builds the explicit Q/DQ graph. Only the dispatch is changed here, the quantization code is the
library's own.

Calibration images come from runs/quant/calib_train.yaml, whose 'val' entry points at the training images, because
the exporter always calibrates on the 'val' split.

Usage: python blade/ptq_trt.py --seeds 0 1 2
"""

import argparse
import shutil

from pathlib import Path

import trt_level
import ultralytics.utils.export.engine as eng
from run_kd import OUT
from ultralytics import YOLO

QOUT = OUT / "quant"
CALIB = QOUT / "calib_train.yaml"
_onnx2engine = eng.onnx2engine


def onnx2engine_qdq(onnx_file, output_file=None, workspace=None, quantize=None, dynamic=False,
                    shape=(1, 3, 640, 640), dla=None, dataset=None, metadata=None, verbose=False, prefix=""):
    """Insert Q/DQ with ModelOpt ONNX PTQ first, then build the explicit-quantization engine."""
    if quantize == 8 and dataset is not None:
        qdq = Path(onnx_file).with_suffix(".int8.onnx")
        # CPU calibration takes hours: reuse the Q/DQ graph of the same seed (the P1 folder holds fixed weights);
        # delete it to recalibrate
        if qdq.exists():
            print(f"{prefix} reusing calibrated {qdq}", flush=True)
            onnx_file = str(qdq)
        else:
            onnx_file = eng.modelopt_quantize_onnx(onnx_file, 8, dataset, shape, dynamic, prefix)
    return _onnx2engine(onnx_file, output_file, workspace, quantize, dynamic, shape, dla, None, metadata, verbose,
                        prefix)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--level", type=int, default=1, help="TensorRT builder optimization level, see trt_level.py")
    a = p.parse_args()
    trt_level.pin(a.level)
    eng.onnx2engine = onnx2engine_qdq
    folder = QOUT / "P1"
    folder.mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        pt = folder / f"E03_s{s}.pt"
        if not pt.exists():
            shutil.copy(QOUT / "weights" / f"E03_s{s}.pt", pt)
        f = YOLO(str(pt)).export(format="engine", quantize=8, data=str(CALIB), fraction=1.0, imgsz=1024, batch=1,
                                 dynamic=False, device=0)
        print("P1 engine", s, f, flush=True)


if __name__ == "__main__":
    main()
