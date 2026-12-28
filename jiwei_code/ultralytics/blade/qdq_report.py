"""Chapter 3: where does an INT8 Q/DQ ONNX graph quantize? Counts quantized inputs per op type and per module family.

An op counts as INT8 when one of its inputs comes from a DequantizeLinear node. Module families follow the ONNX node
names (/model.<i>/...) and the model yaml: HFP layers 11/13/18, SDP 14/19, C2PSA 10, and the PSA attention inside the layer-27 C3k2.

Usage: python blade/qdq_report.py runs/quant/P2/E03_s0.onnx [more.onnx ...]
"""

import re
import sys
from collections import Counter, defaultdict

import onnx

FAMILY = {"10": "C2PSA", "11": "HFP", "13": "HFP", "18": "HFP", "14": "SDP", "19": "SDP"}


def family(name):
    m = re.match(r"/model\.(\d+)/", name)
    if not m:
        return "other"
    i = m.group(1)
    if i in FAMILY:
        sub = "dct" if FAMILY[i] == "HFP" and "MatMul" in name and not re.search(r"/(gap|gmp|fuse|sp|out)/", name) else ""
        return FAMILY[i] + (f"-{sub}" if sub else "")
    if "/attn/" in name:
        return "neck-PSA"  # attention block inside the layer-27 C3k2
    return "head" if int(i) >= 28 else ("backbone" if int(i) < 10 else "neck")


def report(path):
    g = onnx.load(path, load_external_data=False).graph
    producer = {o: n for n in g.node for o in n.output}
    quant, total = defaultdict(Counter), defaultdict(Counter)
    for n in g.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        fam = family(n.name)
        total[fam][n.op_type] += 1
        if any(producer.get(i) is not None and producer[i].op_type == "DequantizeLinear" for i in n.input):
            quant[fam][n.op_type] += 1
    nq = sum(n.op_type == "QuantizeLinear" for n in g.node)
    print(f"\n== {path}  ({nq} QuantizeLinear)")
    for fam in sorted(total):
        ops = [k for k in ("Conv", "MatMul", "Gemm", "Mul", "Add", "Softmax") if total[fam][k]]
        print(f"  {fam:10s} " + "  ".join(f"{k} {quant[fam][k]}/{total[fam][k]}" for k in ops))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
