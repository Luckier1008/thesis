"""Chapter 3: collect runs/quant/<group>_s<seed>/metrics.json into runs/quant/summary.md and summary.csv.

Usage: python blade/quant_summary.py
"""

import csv
import json
import statistics as st

from run_kd import OUT

QOUT = OUT / "quant"
GROUPS = [
    ("F0", "PyTorch FP32, rect letterbox (chapter-2 protocol)"),
    ("F0sq", "PyTorch FP32, 1024x1024 letterbox (chapter-3 baseline)"),
    ("F1", "TensorRT FP16, opt level 3"),
    ("F1L1", "TensorRT FP16, opt level 1"),
    ("P1", "TensorRT INT8, ModelOpt ONNX PTQ (Ultralytics TRT11 path), entropy calib, 459 train images"),
    ("P2", "TensorRT INT8, ModelOpt PTQ = QAT at epoch 0 (Conv/Linear only), max calib, 8x8 train batches"),
    ("P2p", "TensorRT INT8, as P2 but activation ranges from a 99.99th-percentile histogram (weights per-channel max)"),
    ("Q1", "TensorRT INT8, Ultralytics QAT from P2 (max calib), 20 epochs, best epoch on val"),
    ("Q1p", "TensorRT INT8, QAT from P2p (percentile activation ranges), 20 epochs, best epoch on val"),
    ("Q2", "TensorRT INT8, QAT + FP32 self-distillation"),
]
KEYS = [("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"), ("AP75", "AP75"), ("AP_S", "AP_S"), ("AP_crack", "AP crack"),
        ("R_lt16", "R<16")]


def fmt(v):
    return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def main():
    rows, base = [], None
    lat_file = QOUT / "latency.json"  # quant_latency.py: all engines back to back on an idle GPU
    lat = json.loads(lat_file.read_text()) if lat_file.exists() else {}
    for g, desc in GROUPS:
        ms = [json.loads(p.read_text()) for s in range(3) if (p := QOUT / f"{g}_s{s}" / "metrics.json").exists()]
        if not ms:
            continue
        r = dict(group=g, desc=desc, n=len(ms))
        for k, _ in KEYS:
            r[k] = [m["scores"]["all"][k] for m in ms]
        r["e2e"] = st.mean(m["latency_ms_e2e"] for m in ms)
        inf = [m["latency_ms_infer"] for m in ms if "latency_ms_infer" in m]
        r["infer"] = st.mean(inf) if inf else None
        timed = [lat[k] for s in range(3) if (k := f"{g}_s{s}") in lat]
        if timed:
            r["infer"], r["e2e"] = (st.mean(t[k] for t in timed) for k in ("infer", "e2e"))
        r["size"] = ms[0]["size_mb"]
        if g == "F0sq":
            base = r
        rows.append(r)

    lines = [
        "# Chapter 3 quantization results (start: chapter-2 E0.3, val split 166 images)",
        "",
        "Protocol of eval_kd.evaluate_dets. Mean ± sample std over seeds 0/1/2. Latency: RTX 5070, batch 1, idle machine;",
        "e2e includes Ultralytics pre/post-processing, infer is the forward pass only. Δ is against F0sq.",
        "",
        "| group | setting | n | " + " | ".join(k[1] for k in KEYS) + " | Δ mAP50-95 | infer ms | e2e ms | file MB |",
        "|---|---|---:|" + "---:|" * (len(KEYS) + 4),
    ]
    for r in rows:
        delta = f"{st.mean(r['mAP50_95']) - st.mean(base['mAP50_95']):+.2f}" if base else ""
        infer = f"{r['infer']:.2f}" if r["infer"] is not None else ""
        lines.append(f"| {r['group']} | {r['desc']} | {r['n']} | " + " | ".join(fmt(r[k]) for k, _ in KEYS)
                     + f" | {delta} | {infer} | {r['e2e']:.1f} | {r['size']} |")
    (QOUT / "summary.md").write_text("\n".join(lines) + "\n")
    with (QOUT / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", *[k for k, _ in KEYS], "infer_ms", "e2e_ms", "size_mb"])
        for r in rows:
            w.writerow([r["group"], r["n"], *[round(st.mean(r[k]), 2) for k, _ in KEYS],
                        r["infer"] and round(r["infer"], 2), round(r["e2e"], 2), r["size"]])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
