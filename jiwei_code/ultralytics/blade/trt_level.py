"""Pin TensorRT's builder optimization level for chapter-3 engines.

On this RTX 5070 (Blackwell, sm_120) TensorRT 10.16 cannot build any INT8 engine with FP16 fallback at optimization
level >= 2 (default 3): Myelin fails with "Could not find any implementation for node ForeignNode[...QuantizeLinear...]",
for implicit calibration and explicit Q/DQ alike, and for the stock YOLO26s as well as our model. Levels 0 and 1 build.
All engines compared in chapter 3 (FP16 and INT8) are built at the same level so latencies are comparable.

Import and call `pin(level)` before exporting; Ultralytics' onnx2engine is used unchanged.
"""

import tensorrt as trt

_create = trt.Builder.create_builder_config


def pin(level=1):
    """Make every new TensorRT builder config use `level`."""

    def create(self):
        config = _create(self)
        config.builder_optimization_level = level
        return config

    trt.Builder.create_builder_config = create
    return level
