"""Compare matched seeds on both checkpoints and each validation subset."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from sweep_kd import DEST, OUT, WEIGHTS

cols = ["mAP50", "mAP50_95", "AP75", "AP_S", "AP_crack", "R_lt16"]
old = pd.read_csv(OUT / "runs.csv")
old["group"] = old.group.replace({"E": "E0.5"})
frames = [old]
for weight in WEIGHTS:
    for path in sorted(DEST.glob(f"kd_joint_w{weight}_s*/metrics.json")):
        frame = pd.DataFrame(json.loads(path.read_text()))
        assert len(frame) == 6
        frames.append(frame.assign(group="E" + weight))
df = pd.concat(frames, ignore_index=True)
df.to_csv(DEST / "runs.csv", index=False)
keys = ["stage", "split", "group"]
summary = df.groupby(keys)[cols].agg(["mean", "std"])
summary.columns = ["_".join(x) for x in summary.columns]
summary.insert(0, "n", df.groupby(keys).size())
summary.to_csv(DEST / "summary.csv")
paired = []
for weight in WEIGHTS:
    for ref in ("A", "B", "C", "D", "E0.5"):
        new, baseline = [df[df.group == g].set_index(["stage", "split", "seed"])[cols] for g in ("E" + weight, ref)]
        if len(new):
            paired.append((new - baseline.loc[new.index]).assign(pair=f"E{weight}-{ref}"))
if paired:
    pd.concat(paired).to_csv(DEST / "paired.csv")
lines = ["# HS-FPN-LFM 高频权重实验", "", "A 原始模型，B 空间，C 低频，D 高频，E 后的数字为联合蒸馏高频权重。单位为 %，报告均值与样本标准差。n 小于 3 的组仅供查看进度。", ""]
for (stage, split), sub in summary.groupby(level=[0, 1]):
    lines += [f"## {stage} / {split}", "", "|组别|n|" + "|".join(cols) + "|", "|---|---|" + "---|" * len(cols)]
    for (_, _, g), r in sub.iterrows():
        values = [f"{r[c+'_mean']:.2f}" + (f" ± {r[c+'_std']:.2f}" if r.n > 1 else "") for c in cols]
        lines.append(f"|{g}|{int(r.n)}|" + "|".join(values) + "|")
    lines.append("")
(DEST / "summary.md").write_text("\n".join(lines))
fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
data = df.query("stage == 'best' and split == 'all'")
groups = sorted(data.group.unique())
for ax, col in zip(axes.flat, cols):
    for i, g in enumerate(groups):
        values = data.loc[data.group == g, col]
        ax.scatter([i] * len(values), values, s=18, color="#8496aa")
        ax.errorbar(i, values.mean(), yerr=values.std() if len(values)>1 else None, fmt="D", capsize=4,
                    color="#087c72" if g.startswith("E") else "#344b78")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_title(col.replace("R_lt16", "Recall <16 px") + " (%)")
    ax.grid(axis="y", alpha=.2)
fig.suptitle("Validation / best checkpoints     •     seeds and mean ± SD")
fig.savefig(DEST / "comparison.png", dpi=160)
