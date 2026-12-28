"""Chapter 3: which precision does each layer of an Ultralytics TensorRT engine actually run in?

Reads the Ultralytics engine file (4-byte metadata length, JSON metadata, serialized engine), then the TensorRT engine
inspector's per-layer JSON (detailed only when the engine was built with ProfilingVerbosity.DETAILED, as Ultralytics
does for INT8). Prints layer counts by type and by input data type.

Usage: python blade/engine_report.py runs/quant/P2/E03_s0.engine [-v]
"""

import json
import sys
from collections import Counter

import tensorrt as trt


def load(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(4), byteorder="little")
        try:
            json.loads(f.read(n).decode("utf-8"))
        except UnicodeDecodeError:
            f.seek(0)  # plain engine without Ultralytics metadata
        return trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())


def report(path, verbose=False):
    engine = load(path)
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info["Layers"]
    print(f"\n== {path}: {len(layers)} layers")
    if isinstance(layers[0], str):
        print("  engine built without detailed profiling verbosity; layer names only")
        for name in layers[: 40 if verbose else 10]:
            print("  ", name[:160])
        return
    by = Counter()
    for layer in layers:
        dtypes = sorted({str(t.get("Format/Datatype", "?")).split(" ")[-1] for t in layer.get("Inputs", [])})
        kind = layer.get("LayerType", "?")
        by[kind, ",".join(dtypes)] += 1
        if verbose:
            print(f"  {kind:18s} {','.join(dtypes):24s} {layer.get('Name', '')[:110]}")
    for (kind, dt), n in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d}  {kind:22s} inputs: {dt}")


if __name__ == "__main__":
    for p in [a for a in sys.argv[1:] if not a.startswith("-")]:
        report(p, "-v" in sys.argv)
