"""Evaluate exported students and regenerate paired tables, plots and conclusions from completed runs."""

import argparse
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from faster_coco_eval import COCO, COCOeval_faster

import coco_eval as ev
from run_kd import OUT

LABELS = dict(base="A", spatial="B", low="C", high="D", joint="E")
COLS = ["mAP50", "mAP50_95", "AP75", "AP_S", "AP_crack", "R_lt16"]
truth = json.loads(Path(ev.GT).read_text())
images = {x["id"]: x for x in truth["images"]}
real = {i for i, im in images.items() if im["file_name"].startswith(("blocky_", "slender_"))}
subsets = dict(all=set(images), real=real, synthetic=set(images) - real)
targets = defaultdict(list)
bins = {}
for a in truth["annotations"]:
    i = a["image_id"]
    targets[i, a["category_id"]].append(a)
    pts = np.array(a["segmentation"][0]).reshape(4, 2)
    length = (
        np.linalg.norm(np.diff(pts[:3], axis=0), axis=1).min() * 1024 / max(images[i]["width"], images[i]["height"])
    )
    bins[a["id"]] = int(length >= 8) + int(length >= 16)
assert len(real) == 70 and len(images) == 166 and np.bincount(list(bins.values())).tolist() == [124, 133, 96]


def match(detections, limit=49):
    """Accept full tied score groups; do not tune per class, subset or size."""
    hits, errors, threshold = set(), [], None
    for score, block in groupby(sorted(detections, key=lambda x: -x["score"]), key=lambda x: x["score"]):
        more, fp = set(), []
        for d in block:
            opts = [a for a in targets[d["image_id"], d["category_id"]] if a["id"] not in hits and a["id"] not in more]
            vals = ev.iou([d["bbox"]], [a["bbox"] for a in opts])[0]
            if opts and vals.max() >= 0.5:
                more.add(opts[vals.argmax()]["id"])
            else:
                fp.append(d["image_id"])
        if len(errors) + len(fp) > limit:
            break
        hits.update(more)
        errors.extend(fp)
        threshold = score
    return hits, errors, threshold


def positive_ids():
    """COCO uses matched GT id 0 as its unmatched sentinel. Keep original IDs for geometry and training."""
    return {**truth, "annotations": [dict(a, id=j) for j, a in enumerate(truth["annotations"], 1)]}


def evaluate_dets(dets):
    gt = COCO(positive_ids())
    dt = gt.loadRes(dets)
    hits, errors, threshold = match(dets)
    results = {}
    for split, ids in subsets.items():
        co = COCOeval_faster(gt, dt, "bbox")
        co.params.imgIds = sorted(ids)
        co.evaluate()
        co.accumulate()
        p = np.asarray(co.eval["precision"])[:, :, :, :, -1]

        def ap(t=None, c=None, area=0):
            v = p[slice(None) if t is None else t, :, slice(None) if c is None else c, area]
            valid = v[v > -1]
            return 100 * float(valid.mean()) if valid.size else None

        gtids = {a["id"] for a in truth["annotations"] if a["image_id"] in ids}
        fp = sum(i in ids for i in errors)
        r = dict(
            n_img=len(ids),
            n_gt=len(gtids),
            mAP50=ap(0),
            mAP50_95=ap(),
            AP75=ap(5),
            AP_S=ap(area=1),
            AP_M=ap(area=2),
            AP_L=ap(area=3),
            **{f"AP_{n}": ap(c=j) for j, n in enumerate(ev.CLS)},
            threshold=threshold,
            TP=len(gtids & hits),
            FP=fp,
            FP_img=fp / len(ids),
        )
        for key, idx in [("lt8", {0}), ("8_16", {1}), ("ge16", {2}), ("lt16", {0, 1})]:
            group = {j for j in gtids if bins[j] in idx}
            r[f"N_{key}"] = len(group)
            r[f"TP_{key}"] = len(group & hits)
            r[f"R_{key}"] = 100 * len(group & hits) / len(group) if group else None
        results[split] = r
    assert results["all"]["FP"] <= 49 and results["all"]["N_lt16"] == 257
    return results


def evaluate(name):
    folder = OUT / name
    meta = json.loads((folder / "trained.json").read_text())
    ev.RUNS = OUT
    fixed = OUT / "instances_val_eval.json"
    fixed.write_text(json.dumps(positive_ids()))
    raw_gt = ev.GT
    ev.GT = str(fixed)
    rows = []
    for stage in ("best", "last"):
        stats = ev.evaluate(name, weights=stage)
        filename = "coco_dets.json" if stage == "best" else "coco_dets_last.json"
        dets = json.loads((OUT / f"{name}_val" / filename).read_text())
        scores = evaluate_dets(dets)
        raw = COCO(raw_gt)
        legacy = COCOeval_faster(raw, raw.loadRes(dets), "bbox")
        legacy.evaluate()
        legacy.accumulate()
        scores["all"]["legacy_mAP50_95"] = ev.ap(legacy.eval["precision"])
        assert abs(stats["mAP50_95"] - scores["all"]["mAP50_95"]) < 0.051
        for split, values in scores.items():
            rows.append(
                dict(
                    run=name,
                    group=meta.get("group") or LABELS[meta["mode"]],
                    seed=meta["seed"],
                    stage=stage,
                    split=split,
                    best_epoch=stats["best_epoch"],
                    **values,
                )
            )
        print(stage, scores["all"])
    ev.GT = raw_gt
    tmp = folder / "metrics.tmp"
    tmp.write_text(json.dumps(rows, indent=2, allow_nan=False))
    tmp.replace(folder / "metrics.json")


def charts(best, runs):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    colors = ["#465464", "#0c77ae", "#ad7121", "#8352ab", "#00886c"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for (mode, label), color in zip(LABELS.items(), colors):
        d = best[best.group == label]
        if d.empty:
            continue
        series = [pd.read_csv(OUT / run / "results.csv") for run in d.run]
        for panel, key, title in zip(
            ax.flat,
            ["metrics/mAP50-95(B)", "metrics/mAP50(B)", "train/box_loss", "train/dis_loss"],
            ["Validation mAP50–95 (%)", "Validation mAP50 (%)", "Training box loss", "Weighted distillation loss"],
        ):
            if key not in series[0]:
                continue
            y = np.array([r[key] for r in series]) * (100 if key.startswith("metrics") else 1)
            x = np.arange(1, y.shape[1] + 1)
            panel.plot(x, y.mean(0), color=color, label=f"{label}  {mode}", linewidth=1.6)
            panel.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.09)
            panel.set(title=title, xlabel="Epoch")
            panel.grid(alpha=0.18)
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("HS-FPN-LFM  /  Training curves   •   mean and seed range")
    fig.savefig(OUT / "curves.png", dpi=165)
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for panel, k, title in zip(
        ax.flat,
        ["mAP50_95", "AP_S", "AP_crack", "R_lt16"],
        ["COCO mAP50–95", "COCO small AP", "Crack AP", "Recall below 16 px  /  ≤49 FP"],
    ):
        for j, ((mode, label), color) in enumerate(zip(LABELS.items(), colors)):
            v = best[best.group == label][k]
            if not len(v):
                continue
            panel.scatter([j] * len(v), v, alpha=0.6, s=22, color=color)
            panel.plot([j - 0.2, j + 0.2], [v.mean()] * 2, lw=3, color=color)
            panel.annotate(
                f"{v.mean():.2f}", (j, v.max()), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9
            )
        panel.set_xticks(range(5), [f"{v}\n{k}" for k, v in LABELS.items()])
        panel.set(title=title, ylabel="%", xlim=(-0.5, 4.5))
        panel.margins(y=0.25)
        panel.grid(axis="y", alpha=0.2)
    fig.suptitle(f"HS-FPN-LFM  /  Best checkpoints   •   {runs} completed runs")
    fig.savefig(OUT / "comparison.png", dpi=165)
    plt.close(fig)


def summarize():
    paths = sorted(OUT.glob("kd_*_s*/metrics.json"))
    if not paths:
        return
    df = pd.DataFrame([row for path in paths for row in json.loads(path.read_text())])
    df = df.sort_values(["group", "seed", "stage", "split"])
    df.to_csv(OUT / "runs.csv", index=False, float_format="%.6f")
    measures = COLS + ["AP_erosion", "AP_coating", "R_lt8", "R_8_16", "R_ge16", "FP_img"]
    summary = df.groupby(["stage", "split", "group"])[measures].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT / "summary.csv", float_format="%.6f")
    best = df[(df.stage == "best") & (df.split == "all")]
    charts(best, len(paths))
    lines = [
        "# HS-FPN-LFM 高频低频蒸馏验证结果",
        "",
        f"已评测 {len(paths)}/15 次。以验证集选择 best，所列为验证结果。数值为百分数，± 后为种子间样本标准差。",
        "",
        "COCO 评测副本将标注 ID 从 1 开始编号，避免 ID 0 被判作未匹配。原始数据未改，原口径 AP 见 runs.csv 的 legacy_mAP50_95。",
        "",
        "A 基线　B 空间　C 低频　D 高频　E 联合。全验证集按每个模型最多 49 个误检选择阈值，子集和分桶沿用该阈值。",
        "",
    ]
    for stage, split, title in [
        ("best", "all", "全部 166 张 · best"),
        ("last", "all", "全部 166 张 · last"),
        ("best", "real", "真实 70 张 · best"),
        ("best", "synthetic", "合成 96 张 · best"),
    ]:
        lines.extend(
            [
                f"## {title}",
                "",
                "| 组 | n | mAP50 | mAP50–95 | AP75 | AP_S | AP 裂纹 | R<16 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for g, sub in df[(df.stage == stage) & (df.split == split)].groupby("group"):
            vals = [f"{sub[k].mean():.2f}" + (f" ± {sub[k].std():.2f}" if len(sub) > 1 else "") for k in COLS]
            lines.append(f"| {g} | {len(sub)} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += [
        "## 同种子配对差值 · best（百分点）",
        "",
        "| 组别 | mAP50–95 逐种子差值 | 平均差 | R<16 平均差 |",
        "|---|---|---:|---:|",
    ]
    paired = []
    for x, y in ["EA", "EB", "BA", "EC", "ED"]:
        a, b = [best[best.group == g].set_index("seed")[measures] for g in (x, y)]
        delta = (a - b).dropna(subset=["mAP50_95"])
        if delta.empty:
            continue
        for seed, r in delta.iterrows():
            paired.append(dict(pair=f"{x}-{y}", seed=seed, **r.to_dict()))
        m = delta.mAP50_95
        lines.append(
            f"| {x}−{y} | "
            + ", ".join(f"s{i} {v:+.2f}" for i, v in m.items())
            + f" | {m.mean():+.2f} | {delta.R_lt16.mean():+.2f} |"
        )
    if paired:
        pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False, float_format="%.6f")
    if len(paths) == 15:
        assert len(paired) == 15 and len(best) == 15

        def wins(pair):
            d = [row for row in paired if row["pair"] == pair]
            return (
                sum(r["mAP50_95"] > 0 for r in d) >= 2
                and sum(r["mAP50_95"] for r in d) > 0
                and sum(r["R_lt16"] for r in d) >= 0
            )

        choice = "E 联合" if wins("E-A") and wins("E-B") else ("B 空间" if wins("B-A") else "A 基线")
        lines.extend(
            [
                "",
                f"按预设主对照规则，优先选择 **{choice}**。该规则要求 mAP50–95 平均提高、至少两个种子提高且平均细目标召回不降。",
                "",
                "C、D 保留单频原系数。E 与 B 的差值包含子带权重和损失变换的共同影响。三个种子不能单独证明统计显著性。",
            ]
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output:
        OUT = args.output.resolve()
    if args.name:
        evaluate(args.name)
    if not args.output:
        summarize()
