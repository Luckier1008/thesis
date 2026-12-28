"""Quantization chapter: write the thesis record tables from the raw json results (no hand-copied numbers in tables).

Usage: python blade/quant_report.py
"""

import csv
import json
import shutil
import statistics as st
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
Q = ROOT / "runs/quant"
DST = Path("/home/cw0032/thesis/实验结果记录/量化_INT8实验汇总")
GROUPS = [
    ("F0sq", "FP32（PyTorch）", "基准"),
    ("F1L1", "FP16（TensorRT）", "—"),
    ("P1", "INT8 PTQ-1", "ONNX 层面量化，熵校准，459 张训练图"),
    ("P2", "INT8 PTQ-2", "ModelOpt，max 校准（Ultralytics QAT 默认）"),
    ("P2p", "INT8 PTQ-3", "同 PTQ-2，激活改用 percentile 99.99 校准"),
    ("Q1", "INT8 QAT-1", "从 PTQ-2 出发训练 20 epoch"),
    ("Q1p", "INT8 QAT-2", "从 PTQ-3 出发训练 20 epoch"),
]
KEYS = [("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"), ("AP75", "AP75"), ("AP_S", "AP_S"), ("AP_M", "AP_M"),
        ("AP_L", "AP_L"), ("AP_erosion", "AP 前缘侵蚀"), ("AP_coating", "AP 涂层脱落"), ("AP_crack", "AP 裂纹"),
        ("R_lt8", "R<8"), ("R_lt16", "R<16")]
SPLITS = [("all", "全验证集 166 张"), ("real", "真实图像 70 张"), ("synthetic", "合成图像 96 张")]
M = {(g, s): json.loads((Q / f"{g}_s{s}/metrics.json").read_text()) for g, *_ in GROUPS for s in range(3)}
LAT = json.loads((Q / "latency.json").read_text())


def ms(v):
    return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"


def get(g, split, k):
    return [M[g, s]["scores"][split][k] for s in range(3)]


def table(head, rows):
    return "\n".join(["|" + "|".join(head) + "|", "|---" * len(head) + "|", *("|" + "|".join(r) + "|" for r in rows)])


def main_tables():
    out = []
    for split, title in SPLITS:
        base = st.mean(get("F0sq", split, "mAP50_95"))
        rows = [[n, *(ms(get(g, split, k)) for k, _ in KEYS), f"{st.mean(get(g, split, 'mAP50_95')) - base:+.2f}"]
                for g, n, _ in GROUPS]
        out.append(f"### {title}\n\n" + table(["方案", *(h for _, h in KEYS), "Δ mAP50-95"], rows))
    return "\n\n".join(out)


def speed_table():
    rows = []
    for g, n, _ in GROUPS:
        inf, e2e = (st.mean(LAT[f"{g}_s{s}"][k] for s in range(3)) for k in ("infer", "e2e"))
        rows.append([n, f"{inf:.2f}", f"{e2e:.2f}", f"{1000 / e2e:.0f}", f"{M[g, 0]['size_mb']:.1f}"])
    return table(["方案", "推理 (ms)", "端到端 (ms)", "端到端 FPS", "文件 (MB)"], rows)


def seed_table():
    base = get("F0sq", "all", "mAP50_95")
    return table(["方案", "种子 0", "种子 1", "种子 2"],
                 [[n, *(f"{v:.2f}（{v - b:+.2f}）" for v, b in zip(get(g, "all", "mAP50_95"), base))] for g, n, _ in GROUPS])


def sens_table():
    d = json.loads((Q / "sens/s0.json").read_text())
    names = [("backbone-P1P3", "骨干 P1–P3（层 0–4）"), ("backbone-P4P5", "骨干 P4–P5 与 SPPF（层 5–9）"), ("C2PSA", "C2PSA"),
             ("HFP-gate", "HFP 门控卷积"), ("HFP-out", "HFP 输出卷积"), ("SDP", "SDP 的 q/kv 投影"),
             ("neck-topdown", "颈部自顶向下 C3k2"), ("neck-bottomup", "颈部自底向上"), ("neck-27", "层 27 C3k2 + PSA"),
             ("head", "检测头 stem"), ("head-P3", "　检测头 P3 尺度"), ("head-P4", "　检测头 P4 尺度"), ("head-P5", "　检测头 P5 尺度"),
             ("all-weights-float", "全部权重"), ("all-acts-float", "全部激活"), ("all-float", "全部（即 FP32）")]
    b = d["none"]["mAP50_95"]
    return table(["退回浮点的部分", "mAP50-95", "回升"],
                 [["无（全部量化）", f"{b:.2f}", "—"], *([n, f"{d[k]['mAP50_95']:.2f}", f"{d[k]['mAP50_95'] - b:+.2f}"] for k, n in names)])


def control_table():
    qc = json.loads((Q / "qat_check.json").read_text())
    ft = {w: [json.loads((Q / f"FT/check_s{s}_{w}.json").read_text()) for s in range(3)] for w in ("best", "last")}
    rows = [["微调前 FP32", ms(get("F0sq", "all", "mAP50_95")), "同左"]]
    rows.append(["FP32 微调", *(ms([r["fp32"] for r in ft[w]]) for w in ft)])
    for mode, v, n in (("max", "Q1", "max"), ("percentile", "Q1p", "percentile")):
        rows.append([f"FP32 微调后 PTQ（{n}）", *(ms([r[mode] for r in ft[w]]) for w in ft)])
        rows.append([f"QAT（{n}）", *(ms([qc[f"{v}_s{s}"][f"fakequant_{w}"] for s in range(3)]) for w in ft)])
    return table(["方案（PyTorch 评测）", "best epoch", "最后一个 epoch"], rows)


def stage_table():
    runs = [r for r in csv.DictReader((ROOT / "runs/joint_sweep/runs.csv").open()) if r["stage"] == "best" and r["split"] == "all"]
    col = lambda g, k: [float(r[k]) for r in runs if r["group"] == g]
    ks = ("mAP50", "mAP50_95", "AP_S")
    return table(["阶段", "mAP50", "mAP50-95", "AP_S"], [
        ["结构优化（蒸馏前，FP32）", *(ms(col("A", k)) for k in ks)],
        ["+ 高低频蒸馏 E0.3（FP32）", *(ms(col("E0.3", k)) for k in ks)],
        ["+ INT8 量化（PTQ-3，TensorRT）", *(ms(get("P2p", "all", k)) for k in ks)]])


def plain(md):
    """Markdown table -> space-aligned text; East Asian wide characters count as two columns."""
    width = lambda t: sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t)
    rows = [line.strip("|").split("|") for i, line in enumerate(md.splitlines()) if i != 1]
    w = [max(width(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c + " " * (n - width(c)) for c, n in zip(r, w)).rstrip() for r in rows)


def text_report():
    out = ["INT8 量化与 QAT 实验结果", "",
           "起点：高低频蒸馏模型 E0.3（不含尺寸加权）。验证集 166 张（353 框），输入 1024x1024 正方形补边，batch 1。",
           "数值为 3 个种子的均值 ± 样本标准差，单位 %；QAT 为验证集上的 best epoch。", "",
           "方案说明", plain(table(["方案", "说明"], [[n, d] for _, n, d in GROUPS]))]
    for split, title in SPLITS:
        base = st.mean(get("F0sq", split, "mAP50_95"))
        rows = [[n, *(ms(get(g, split, k)) for k, _ in KEYS), f"{st.mean(get(g, split, 'mAP50_95')) - base:+.2f}"]
                for g, n, _ in GROUPS]
        out += ["", title, plain(table(["方案", *(h for _, h in KEYS), "Δ mAP50-95"], rows))]
    out += ["", "各种子的 mAP50-95（括号内为与同种子 FP32 的差）", plain(seed_table()),
            "", "速度（RTX 5070，TensorRT 10.16，优化级别 1）", plain(speed_table()),
            "", "QAT 与 FP32 微调对照（mAP50-95）", plain(control_table()),
            "", "敏感度扫描（种子 0，max 校准，mAP50-95；层 27 与 P5 的零变化是因为该种子的 P5 分支几乎无输出）", plain(sens_table())]
    return "\n".join(out) + "\n"


TEXT = """# INT8 量化与 QAT 实验汇总

起点：高低频蒸馏模型 E0.3（**不含尺寸加权**）的 3 个种子。数据集 blade_defect_det，校准和训练只用训练集 459 张，评测用验证集 166 张（353 框）。
输入固定 1024×1024 正方形补边，batch 1。评测协议与 `第三章_模型指标汇总/模型指标汇总.md` 相同（该文件的 FP32 按矩形补边评测，E0.3 为 48.28；此处正方形补边为 48.19）。
数值为 3 个种子的均值 ± 样本标准差，单位 %。表格由 `thesis-kd/jiwei_code/ultralytics/blade/quant_report.py` 从原始结果生成。

## 1. 结论

1. **默认的 max 激活校准是 INT8 掉点的主因。** 换成 percentile 99.99 后，INT8 与 FP32 的差距从 −1.50 缩小到 −0.33。
2. **QAT 没有带来提升。** 两组 QAT 与各自的 PTQ 起点基本持平。同配方的 FP32 微调也掉约 1 个点，说明损失主要来自再训练本身。
3. **自研模块可以直接量化。** HFP 的 DCT 投影、注意力的 MatMul/Softmax 保持浮点，其余卷积用 INT8，不需要额外的浮点回退（分模块扫描只做了种子 0）。
4. **在 RTX 5070 上 INT8 没有速度优势。** INT8 推理 3.5–3.9 ms，FP16 为 2.6 ms，且 FP16 精度略高。这块显卡上应选 FP16；INT8 是否更快要在实际部署硬件上测。

建议的 INT8 方案：**PTQ-3**。它与 QAT-2 精度没有可分辨的差别，而且不需要训练。

## 2. 方案说明

{methods}

除检测头 6 个输出卷积外，所有卷积都量化；权重逐通道，激活逐张量。PTQ-1 另外量化了 DCT MatMul、残差加法和部分门控乘法。
QAT：AdamW，lr0 1e-4 线性降到 1e-5，batch 8，无 warmup、mosaic、混合精度，在验证集上选 best epoch。

## 3. 精度

{main}

### 各种子的 mAP50-95（括号内为与同种子 FP32 的差）

{seeds}

## 4. 速度与文件大小

RTX 5070，TensorRT 10.16，优化级别 1；GPU 空闲时逐个测量，每个引擎 60 张图取中位数，再对 3 个种子取均值。

{speed}

INT8 引擎文件比 FP16 大，原因未查明，不能用来说明模型压缩效果。

## 5. 敏感度扫描（种子 0，max 校准，PyTorch 伪量化）

{sens}

层 27 和检测头 P5 的零变化**不代表 P5 对量化不敏感**：种子 0 的 P5 分支几乎不产生检测（FP32 下全验证集的最高置信度只有 0.006），关不关量化都影响不到指标。种子 2 同样如此（0.0002），种子 1 的 P5 正常工作（0.56）。原因未查，与量化无关。

各模块的结果只有一个种子，±0.4 左右的变化应视为波动。“掉点来自激活而非权重”在三个种子上都成立：只把激活退回浮点，种子 0/1/2 为 {acts}。

## 6. QAT 与微调对照

{control}

## 7. 全流程累积

{stage}

前两行为矩形补边，第三行为正方形补边。蒸馏前的模型没有做量化实验。

## 8. 写论文时要注意

- percentile 99.99 是在验证集的种子 0 上从 3 个取值里选出的，QAT 的 best epoch 也在验证集上选，没有独立测试集。percentile 在种子 1 上反而不如 max。
- 只有 3 个种子，标准差约 1，小于 0.5 的差别不能当作结论。
- QAT 只试过一套配方，只能说“该配方下没有提升”，不能说 QAT 对该模型无效。
- 部署模型用的是 one2many 检测头加 NMS，不是无 NMS 的端到端形式。
- TensorRT 10.16 在该显卡上用默认优化级别建不出 INT8 引擎，级别 1 可能影响 INT8 的速度。

适配过程中的问题与处理见同目录 `适配记录.md`。
"""


def main():
    DST.mkdir(parents=True, exist_ok=True)
    acts = " / ".join(
        f"{json.loads((Q / f'sens/s{s}.json').read_text())['all-acts-float']['mAP50_95']:.2f}（FP32 {get('F0sq', 'all', 'mAP50_95')[s]:.2f}）"
        for s in range(3))
    (DST / "量化结果汇总.md").write_text(TEXT.format(
        methods=table(["方案", "说明", "原始结果目录"], [[n, d, f"`runs/quant/{g}_s*`"] for g, n, d in GROUPS]),
        main=main_tables(), seeds=seed_table(), speed=speed_table(), sens=sens_table(), acts=acts,
        control=control_table(), stage=stage_table()))
    (DST / "量化结果汇总.txt").write_text(text_report(), encoding="utf-8")
    with (DST / "量化结果汇总.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "方案", *(h for _, h in KEYS), "推理ms", "端到端ms"])
        for split, _ in SPLITS:
            for g, n, _ in GROUPS:
                w.writerow([split, n, *(ms(get(g, split, k)) for k, _ in KEYS),
                            *(f"{st.mean(LAT[f'{g}_s{s}'][k] for s in range(3)):.2f}" for k in ("infer", "e2e"))])
    with (DST / "逐种子结果.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "方案", "种子", *(h for _, h in KEYS)])
        for split, _ in SPLITS:
            for g, n, _ in GROUPS:
                for s in range(3):
                    w.writerow([split, n, s, *(f"{M[g, s]['scores'][split][k]:.2f}" for k, _ in KEYS)])
    shutil.copy(Q / "NOTES.md", DST / "适配记录.md")


if __name__ == "__main__":
    main()
