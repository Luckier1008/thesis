"""Check blade_defect_det_aug against blade_defect_det and make review previews + README.

  python check_aug_dataset.py      (det-yolo env)
Writes blade_defect_det_aug/preview/*.jpg, size_distribution.png, README.md; prints the count table.
"""
import csv, json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/cw0032/thesis/datasets")
SRC, AUG = ROOT / "blade_defect_det", ROOT / "blade_defect_det_aug"
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
CN = ["前缘侵蚀", "涂层脱落", "裂纹"]
COLORS = [(0, 140, 255), (255, 80, 0), (0, 0, 255)]
SPLITS = ["train", "val", "test"]
PV = AUG / "preview"; PV.mkdir(exist_ok=True)


def load(root, sp):
    return json.loads((root / f"annotations/instances_{sp}.json").read_text())


def counts(gs):
    box, img = Counter(), Counter()
    n = 0
    for g in gs:
        n += len(g["images"])
        for c in range(3):
            box[c] += sum(a["category_id"] == c for a in g["annotations"])
            img[c] += len({a["image_id"] for a in g["annotations"] if a["category_id"] == c})
    return n, box, img


# ---------------------------------------------------------------- counts
groups = {"训练集 train": ["train"], "合并集 val+test": ["val", "test"], "  其中 val": ["val"], "  其中 test": ["test"]}
lines = ["| 集合 | 类别 | 原框数 | 新增框数 | 合并后框数 | 原图片数 | 新增图片数 | 合并后图片数 |", "|---|---|---|---|---|---|---|---|"]
ok = True
for gname, sps in groups.items():
    no, bo, io = counts([load(SRC, s) for s in sps])
    na, ba, ia = counts([load(AUG, s) for s in sps])
    ok &= no == na
    lines.append(f"| {gname} | 全部图片 | | | | {no} | {na} | {no + na} |")
    for c in range(3):
        ok &= bo[c] == ba[c] and io[c] == ia[c]
        lines.append(f"| | {CN[c]} | {bo[c]} | {ba[c]} | {bo[c] + ba[c]} | {io[c]} | {ia[c]} | {io[c] + ia[c]} |")
table = "\n".join(lines)
print(table); print("exact doubling:", ok)

# ---------------------------------------------------------------- label sanity
bad = 0
for sp in SPLITS:
    g = load(AUG, sp); ims = {i["id"]: i for i in g["images"]}
    per = Counter(a["image_id"] for a in g["annotations"])
    for i in g["images"]:
        im = cv2.imread(str(AUG / "images" / sp / i["file_name"]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        assert im is not None, i["file_name"]
        n_yolo = len((AUG / "labels" / sp / (Path(i["file_name"]).stem + ".txt")).read_text().split("\n")) - 1
        n_obb = len((AUG / "labels_obb" / sp / (Path(i["file_name"]).stem + ".txt")).read_text().split("\n")) - 1
        bad += n_yolo != per[i["id"]] or n_obb != per[i["id"]]
    for a in g["annotations"]:
        x, y, w, h = a["bbox"]; im = ims[a["image_id"]]
        bad += not (x >= 0 and y >= 0 and x + w <= im["width"] and y + h <= im["height"] and w > 0 and h > 0)
print("label problems:", bad)

# ---------------------------------------------------------------- leakage
bases = json.load(open(AUG / "bases.json"))
rows = list(csv.DictReader(open(AUG / "file_mapping.csv", encoding="utf-8")))
pool = lambda sp: "train" if sp == "train" else "eval"
leak_bg = set(bases["train"]) & set(bases["eval"])
used_bg = {p: {r["base"] for r in rows if pool(r["split"]) == p} for p in ("train", "eval")}
leak_tpl = [r for r in rows if pool(r["template"].split("/")[0]) != pool(r["split"])]
print("background overlap train/eval:", len(leak_bg), "| bases used:", {k: len(v) for k, v in used_bg.items()},
      "| templates from the other pool:", len(leak_tpl))

# ---------------------------------------------------------------- size distribution (short side at 1024 input)
def sides(root, sps):
    out = {c: [] for c in range(3)}
    for sp in sps:
        g = load(root, sp); ims = {i["id"]: i for i in g["images"]}
        for a in g["annotations"]:
            p = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
            out[a["category_id"]].append(min(cv2.minAreaRect(p)[1]) * 1024 / max(ims[a["image_id"]]["width"], ims[a["image_id"]]["height"]))
    return out


fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
size_lines = []
for r, (nm, sps) in enumerate([("train", ["train"]), ("val+test", ["val", "test"])]):
    so, sa = sides(SRC, sps), sides(AUG, sps)
    for c in range(3):
        bins = np.logspace(0, np.log10(400), 30)
        ax[r, c].hist(so[c], bins, alpha=.55, label=f"original (median {np.median(so[c]):.1f})")
        ax[r, c].hist(sa[c], bins, alpha=.55, label=f"synthetic (median {np.median(sa[c]):.1f})")
        ax[r, c].set(xscale="log", title=f"{nm} - {CLASSES[c]}", xlabel="rotated-box short side (px, 1024 input)")
        ax[r, c].legend(fontsize=8)
        size_lines.append(f"| {nm} | {CN[c]} | {np.median(so[c]):.1f} | {np.median(sa[c]):.1f} |")
plt.tight_layout(); plt.savefig(PV / "size_distribution.png", dpi=130); plt.close()

# ---------------------------------------------------------------- previews
def thumb(path, anns, tw=420):
    im = cv2.imread(str(path)); s = tw / im.shape[1]
    t = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for a in anns:
        p = (np.array(a["segmentation"][0]).reshape(-1, 2) * s).astype(np.int32)
        cv2.polylines(t, [p], True, COLORS[a["category_id"]], 2)
    return t, im


for sp in SPLITS:
    g = load(AUG, sp); by = {}
    for a in g["annotations"]: by.setdefault(a["image_id"], []).append(a)
    tiles, zooms = [], {c: [] for c in range(3)}
    for i in g["images"]:
        t, full = thumb(AUG / "images" / sp / i["file_name"], by[i["id"]])
        cell = np.full((330, 420, 3), 255, np.uint8); cell[18:18 + min(312, t.shape[0])] = t[:312]
        cv2.putText(cell, i["file_name"], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        tiles.append(cell)
        for a in by[i["id"]]:
            x, y, w, h = a["bbox"]; cx, cy = x + w / 2, y + h / 2
            side = max(3 * max(w, h), 0.06 * max(full.shape[:2]), 64)
            X0, Y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            cr = full[Y0:int(Y0 + side), X0:int(X0 + side)].copy()
            s = 240 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            p = ((np.array(a["segmentation"][0]).reshape(-1, 2) - [X0, Y0]) * s).astype(np.int32)
            raw = cr.copy(); cv2.polylines(cr, [p], True, (0, 255, 0), 1)
            z = np.full((258, 484, 3), 255, np.uint8); z[18:18 + raw.shape[0], :raw.shape[1]] = raw; z[18:18 + cr.shape[0], 244:244 + cr.shape[1]] = cr
            cv2.putText(z, i["file_name"], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            zooms[a["category_id"]].append(z)
    for k in range(0, len(tiles), 30):
        part = tiles[k:k + 30]
        while len(part) % 5: part.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(PV / f"overview_{sp}_{k // 30 + 1:02d}.jpg"), np.vstack([np.hstack(part[j:j + 5]) for j in range(0, len(part), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for c, zs in zooms.items():
        for k in range(0, len(zs), 40):
            part = zs[k:k + 40]
            while len(part) % 4: part.append(np.full_like(zs[0], 255))
            cv2.imwrite(str(PV / f"zoom_{sp}_{CLASSES[c]}_{k // 40 + 1:02d}.jpg"), np.vstack([np.hstack(part[j:j + 4]) for j in range(0, len(part), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

# ---------------------------------------------------------------- README
(AUG / "README.md").write_text(f"""# blade_defect_det_aug（待检阅，尚未并入 blade_defect_det）

把 blade_defect_det 中的**真实**缺陷提取出来，经过形态、长度、宽度等变换后，融合到 `zipdata/self/images/正常图像` 的正常叶片图上。
每张原图对应生成一张合成图，各类缺陷的个数与原图相同，因此合并后各集合、各类别的框数和图片数都正好翻倍。
生成脚本：`../build_aug_dataset.py`（固定随机种子 2026）。核对脚本：`../check_aug_dataset.py`。

## 数量

{table}

## 生成方法
- **缺陷素材库**（`_bank/`，拼图 `_bank/sheet_*.jpg`）：
  - 只使用真实缺陷，已有的合成裂纹不作为素材。
  - 侵蚀和涂层脱落：先用 inpaint 估计去掉缺陷后的背景，在 Lab 色差图上分割出缺陷，保存逐通道比值 图像/背景。叶片边缘处只保留落在叶片一侧的部分。
  - 裂纹：沿用 `zipdata/self/synth_crack.py` 的暗度比模板。
- **变换**：
  - 整体尺寸：按原缺陷在 1024 输入下的大小，乘以 0.8–1.25；
  - 长度和宽度分别拉伸 0.75–1.35 倍；
  - 弹性形变（平滑随机位移场）、边缘膨胀或腐蚀、旋转、翻转、强度 0.75–1.15 倍；
  - 裂纹另外有截断、弯曲、线宽变化（沿用 `render_crack`）。
- **放置**：
  - 叶片掩膜沿用 `synth_generate.blade_mask`；底图只用人工审核过的 83 张白名单图，每次随机裁剪（保留 50%–90% 面积）并随机水平翻转；
  - 侵蚀放在叶片边缘附近，方向沿边缘；涂层脱落和裂纹放在叶片内部；缺陷之间不重叠；
  - 融合公式 out = bg × (1 + α(ratio − 1))，并补上与底图噪声一致的颗粒。
- **防泄漏**：
  - 训练集只用训练集里的缺陷和训练底图；val/test 只用 val+test 里的缺陷和评估底图；
  - 两组底图不重叠，并且与已有合成裂纹图的划分保持一致。
  - 核对结果：底图重叠 {len(leak_bg)} 张，跨集合使用的素材 {len(leak_tpl)} 个。

## 尺寸分布（旋转框短边，1024 输入下的像素，中位数）

| 集合 | 类别 | 原始 | 合成 |
|---|---|---|---|
{chr(10).join(size_lines)}

直方图见 `preview/size_distribution.png`。

## 目录
- `images/{{train,val,test}}/aug_<原图名>.jpg`：合成图。文件名里的原图名表示"按这张原图的缺陷组成生成"，画面内容与原图无关。
- `labels/`（YOLO 水平框）、`labels_obb/`（YOLO-OBB 旋转框）、`annotations/instances_*.json`（COCO 格式，与原数据集一致）
- `labelme/{{split}}/*.json`：可用 X-AnyLabeling 或 labelme 打开并修改，`imagePath` 指向 `../../images/...`
- `file_mapping.csv`：每个缺陷的底图、裁剪窗口、素材来源和全部变换参数
- `preview/overview_*.jpg`：整图缩略图（橙色 = 侵蚀，蓝色 = 涂层脱落，红色 = 裂纹）
- `preview/zoom_*.jpg`：缺陷特写（左边是原样，右边加了框）

## 检阅后合并
确认无误后，再把这些文件合并进 blade_defect_det：重写 COCO json、file_mapping.csv 和 README，并重新生成 `code/data/blade_valtest`。
""", encoding="utf-8")
print("README + previews written to", AUG)
