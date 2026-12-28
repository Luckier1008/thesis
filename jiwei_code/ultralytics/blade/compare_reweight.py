"""Compare weighted-loss E0.3 runs against the unweighted E0.3 run of the same seed and the reference groups."""
import json

import pandas as pd

from reweight_kd import DEST, SWEEP, VARIANTS, WEIGHT

COLS = ["mAP50", "mAP50_95", "AP75", "AP_S", "AP_M", "AP_L", "AP_erosion", "AP_coating", "AP_crack", "R_lt8", "R_lt16"]
BASE = f"E{WEIGHT}"
REFERENCE = ["A", "C", BASE]
ref = pd.read_csv(SWEEP / "runs.csv")
frames = [ref[ref.group.isin(REFERENCE)]]
for variant in VARIANTS:
    for path in sorted(DEST.glob(f"kd_joint_w{WEIGHT}_{variant}_s*/metrics.json")):
        frame = pd.DataFrame(json.loads(path.read_text()))
        assert len(frame) == 6 and set(frame.group) == {f"{BASE}+{variant}"}, path
        frames.append(frame)
df = pd.concat(frames, ignore_index=True)
df.to_csv(DEST / "runs.csv", index=False)
order = REFERENCE + [f"{BASE}+{v}" for v in VARIANTS]
keys = ["stage", "split", "group"]
summary = df.groupby(keys)[COLS].agg(["mean", "std"])
summary.columns = ["_".join(x) for x in summary.columns]
summary.insert(0, "n", df.groupby(keys).size())
summary.to_csv(DEST / "summary.csv")

new_seeds = sorted(df[df.group.str.contains(r"\+")].seed.unique())
paired = []
for variant in VARIANTS:
    g = f"{BASE}+{variant}"
    new = df[df.group == g].set_index(["stage", "split", "seed"])[COLS]
    base = df[df.group == BASE].set_index(["stage", "split", "seed"])[COLS]
    if len(new):
        paired.append((new - base.loc[new.index]).assign(pair=f"{g} − {BASE}"))
paired = pd.concat(paired) if paired else pd.DataFrame()
if len(paired):
    paired.to_csv(DEST / "paired.csv")


def table(rows, header):
    out = ["|" + "|".join(header) + "|", "|" + "---|" * len(header)]
    out += ["|" + "|".join(r) + "|" for r in rows]
    return out


lines = [
    "# HS-FPN-LFM：E0.3 联合蒸馏 + 检测损失实例加权",
    "",
    "A 原始学生，C 仅低频蒸馏，E0.3 高低频联合蒸馏（α=0.3）。"
    "+cls 按训练集类别数逆频率加权（β=1），+size 按框边长 sqrt(wh) 逆幂加权（γ=0.5，参考 32 px，截断 0.5–2），"
    "+both 两者相乘。权重在每个 batch 内按正样本锚点分配质量归一化为平均 1，只作用于学生检测损失，蒸馏项不变。",
    "",
    "单位为 %。参照组为三种子均值 ± 样本标准差；n=1 的组为单种子结果。AP_erosion 为前缘侵蚀，R_lt8/R_lt16 为短边 <8/<16 px 召回。",
    "",
]
for stage, split in [("best", "all"), ("best", "real"), ("best", "synthetic"), ("last", "all")]:
    sub = summary.loc[(stage, split)]
    rows = []
    for g in order:
        if g not in sub.index:
            continue
        r = sub.loc[g]
        rows.append([g, str(int(r.n))] + [f"{r[c + '_mean']:.2f}" + (f" ± {r[c + '_std']:.2f}" if r.n > 1 else "") for c in COLS])
    lines += [f"## {stage} / {split}", ""] + table(rows, ["组别", "n"] + COLS) + [""]
    if len(new_seeds):
        base = df[(df.group == BASE) & (df.stage == stage) & (df.split == split) & df.seed.isin(new_seeds)]
        rows = [[f"{BASE} (同种子 {','.join(map(str, new_seeds))})", str(len(base))] + [f"{base[c].mean():.2f}" for c in COLS]]
        lines += [f"同种子参照：", ""] + table(rows, ["组别", "n"] + COLS) + [""]

if len(paired):
    sel = paired.loc[("best", "all")]
    rows = []
    for seed, r in sel.iterrows():
        rows.append([r.pair, str(seed)] + [f"{r[c]:+.2f}" for c in COLS])
    lines += ["## 相对 E0.3 同种子配对差 · best / all（百分点）", ""] + table(rows, ["对比", "种子"] + COLS) + [""]
    lines += ["E0.3 三种子间 mAP50–95 标准差约 1 个百分点，单种子差值小于该量级时不宜视为有效提升。", ""]
(DEST / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
