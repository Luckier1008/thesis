"""One table: teacher, original YOLO26s and the HS-FPN-LFM student, each before and after E0.3 distillation,
and HS-FPN-LFM with E0.3 + size-weighted loss."""

import json
import sys
from pathlib import Path

import pandas as pd

from run_kd import OUT

DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "model_summary"
MODELS = [
    ("Teacher", "教师 RT-DETRv2-R18vd", 21.86, 150.9),
    ("Y26-A", "原始 YOLO26s（蒸馏前）", 9.95, 58.4),
    ("Y26-E0.3", "原始 YOLO26s + 高低频蒸馏 E0.3", 9.95, 58.4),
    ("A", "学生 YOLO26s-HS-FPN-LFM（蒸馏前）", 14.22, 119.9),
    ("E0.3", "学生 + 高低频蒸馏 E0.3", 14.22, 119.9),
    ("E0.3+size", "学生 + 高低频蒸馏 E0.3 + 尺寸加权", 14.22, 119.9),
]
COLS = [("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"), ("AP75", "AP75"), ("AP_S", "AP_S"), ("AP_M", "AP_M"),
        ("AP_L", "AP_L"), ("AP_erosion", "AP 前缘侵蚀"), ("AP_coating", "AP 涂层脱落"), ("AP_crack", "AP 裂纹"),
        ("R_lt8", "R<8"), ("R_lt16", "R<16")]
students = pd.read_csv(OUT / "reweight/runs.csv")
teacher = pd.DataFrame(json.loads((OUT / "teacher_eval/metrics.json").read_text())).assign(seed=0)
plain = [pd.DataFrame(json.loads(f.read_text())) for f in sorted((OUT / "yolo26s_kd").glob("*/metrics.json"))]
df = pd.concat([students[students.stage == "best"], teacher, *[x[x.stage == "best"] for x in plain]], ignore_index=True)
MODELS = [m for m in MODELS if (df.group == m[0]).any()]

DEST.mkdir(parents=True, exist_ok=True)
lines = [
    "# 教师与学生模型指标汇总（验证集）",
    "",
    "验证集 166 张、353 框（真实 70 张、113 框；合成 96 张、240 框）。输入 1024×1024，单位为 %。",
    "学生为各随机种子 best 检查点的均值 ± 样本标准差（n 列为种子数）；教师为冻结的固定权重，评测结果确定，只有一次。",
    "原始 YOLO26s 与 HS-FPN-LFM 学生使用完全相同的训练管线、超参数、COCO 初始化、教师与蒸馏设置（P3/P4 取各自 Detect 头输入）。",
    "所有模型使用同一份 COCO 标注、同一 COCOeval，预测均取 conf ≥ 0.001、每图最多 100 框。",
    "R<8 / R<16：旋转标注框短边缩放到输入尺度后小于 8 / 16 px 的缺陷（124 / 257 个）召回率，"
    "全验证集每个模型各自限定最多 49 个误检（每图约 0.3 个），同类 IoU ≥ 0.5 一对一匹配。",
    "参数量为全部参数；GFLOPs 为 1024×1024 单张前向，按 torch FlopCounter 统一计算。学生推理时不含教师与投影层。",
    "",
]
rows_csv = []
for split, title in [("all", "全验证集 166 张"), ("real", "真实图像 70 张"), ("synthetic", "合成图像 96 张")]:
    header = ["模型", "n", "参数量 (M)", "GFLOPs"] + [c[1] for c in COLS]
    lines += [f"## {title}", "", "|" + "|".join(header) + "|", "|---|---|" + "---:|" * (len(header) - 2)]
    for key, label, params, flops in MODELS:
        sub = df[(df.group == key) & (df.split == split)]
        assert len(sub) == 1 if key == "Teacher" else 1 <= len(sub) <= 3, (key, split, len(sub))
        cells = []
        for c, name in COLS:
            m, s = sub[c].mean(), sub[c].std()
            cells.append(f"{m:.2f}" if len(sub) == 1 else f"{m:.2f} ± {s:.2f}")
            rows_csv.append(dict(split=split, model=label, n=len(sub), metric=name, mean=round(m, 2),
                                 std=None if len(sub) == 1 else round(s, 2)))
        lines.append(f"|{label}|{len(sub)}|{params:.2f}|{flops:.1f}|" + "|".join(cells) + "|")
    lines.append("")

# Gains relative to the student before distillation and gaps to the teacher, full validation set, means.
mean = df[df.split == "all"].groupby("group")[[c for c, _ in COLS]].mean()
lines += ["## 全验证集均值差（百分点）", "", "|对比|" + "|".join(c[1] for c in COLS) + "|", "|---|" + "---:|" * len(COLS)]
for a, b, name in [("E0.3", "A", "蒸馏后 − 蒸馏前"), ("E0.3+size", "A", "蒸馏+尺寸加权 − 蒸馏前"),
                   ("E0.3+size", "E0.3", "尺寸加权的增量"), ("A", "Teacher", "蒸馏前 − 教师"),
                   ("E0.3", "Teacher", "蒸馏后 − 教师"),
                   ("Y26-E0.3", "Y26-A", "原始 YOLO26s：蒸馏后 − 蒸馏前"), ("Y26-A", "Teacher", "原始 YOLO26s 蒸馏前 − 教师"),
                   ("Y26-E0.3", "Teacher", "原始 YOLO26s 蒸馏后 − 教师"), ("A", "Y26-A", "自研 − 原始（均蒸馏前）"),
                   ("E0.3", "Y26-E0.3", "自研 − 原始（均 E0.3 蒸馏后）")]:
    if a not in mean.index or b not in mean.index:
        continue
    lines.append(f"|{name}|" + "|".join(f"{mean.loc[a, c] - mean.loc[b, c]:+.2f}" for c, _ in COLS) + "|")
lines.append("")
(DEST / "模型指标汇总.md").write_text("\n".join(lines), encoding="utf-8")
wide = pd.DataFrame(rows_csv)
wide["value"] = wide.apply(lambda r: f"{r['mean']:.2f}" if pd.isna(r["std"]) else f"{r['mean']:.2f} ± {r['std']:.2f}", axis=1)
table = wide.pivot_table(index=["split", "model"], columns="metric", values="value", aggfunc="first", sort=False)
table = table[[c[1] for c in COLS]]
table.to_csv(DEST / "模型指标汇总.csv", encoding="utf-8-sig")
print("\n".join(lines))
