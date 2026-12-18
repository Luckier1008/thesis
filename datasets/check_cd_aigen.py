"""Check blade_defect_det_cd_aigen against blade_defect_det, draw review images, write README.md.

  /home/cw0032/thesis/.venv-inpaint/bin/python check_cd_aigen.py
Writes vis/{split}/ (labelled full images), preview/sheet_{split}.jpg (zoomed defects), README.md.
"""
import csv, json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/cw0032/thesis/datasets")
SRC, AUG = ROOT / "blade_defect_det", ROOT / "blade_defect_det_cd_aigen"
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
SPLITS = ["train", "val", "test"]


def coco(root, sp):
    return json.loads((root / f"annotations/instances_{sp}.json").read_text())


def counts(g):
    box = Counter(a["category_id"] for a in g["annotations"])
    img = Counter()
    for c in range(3):
        img[c] = len({a["image_id"] for a in g["annotations"] if a["category_id"] == c})
    return box, img, len(g["images"])


def check_split(sp):
    g = coco(AUG, sp)
    errs = []
    ims = {i["id"]: i for i in g["images"]}
    by = {}
    for a in g["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    for iid, im in ims.items():
        stem = Path(im["file_name"]).stem
        img = cv2.imread(str(AUG / "images" / sp / im["file_name"]))
        if img is None or img.shape[:2] != (im["height"], im["width"]):
            errs.append(f"{sp}/{stem}: image missing or size mismatch")
        yl = (AUG / "labels" / sp / f"{stem}.txt").read_text().split("\n")
        ol = (AUG / "labels_obb" / sp / f"{stem}.txt").read_text().split("\n")
        yl, ol = [l for l in yl if l], [l for l in ol if l]
        anns = by.get(iid, [])
        if not (len(yl) == len(ol) == len(anns)):
            errs.append(f"{sp}/{stem}: label count mismatch")
        for y, o, a in zip(yl, ol, anns):
            yv, ov = np.array(y.split()[1:], float), np.array(o.split()[1:], float).reshape(-1, 2)
            if int(y.split()[0]) != 1 or int(o.split()[0]) != 1 or a["category_id"] != 1:
                errs.append(f"{sp}/{stem}: non coating_detachment label")
            if (ov < 0).any() or (ov > 1).any() or (yv < 0).any() or (yv > 1).any():
                errs.append(f"{sp}/{stem}: box outside image")
            x0, y0 = ov.min(0); x1, y1 = ov.max(0)
            if not np.allclose([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], yv, atol=2e-6):
                errs.append(f"{sp}/{stem}: YOLO and OBB disagree")
            bx = np.array(a["bbox"]) / [im["width"], im["height"], im["width"], im["height"]]
            if not np.allclose(bx, [x0, y0, x1 - x0, y1 - y0], atol=1e-3):
                errs.append(f"{sp}/{stem}: COCO and OBB disagree")
    return errs, g, by


def draw(sp, g, by):
    out = AUG / "vis" / sp; out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for im in g["images"]:
        img = cv2.imread(str(AUG / "images" / sp / im["file_name"]))
        t = max(1, max(img.shape[:2]) // 1500)
        clean = img.copy()
        for a in by.get(im["id"], []):
            poly = np.array(a["segmentation"][0]).reshape(-1, 2)
            cv2.polylines(img, [poly.round().astype(np.int32)], True, (0, 0, 255), t, cv2.LINE_AA)
            # zoomed tile: clean defect | defect with box
            x0, y0 = poly.min(0); x1, y1 = poly.max(0)
            s = max(x1 - x0, y1 - y0) * 2.2 + 30
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            a0, b0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
            a1, b1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
            p1 = cv2.resize(clean[b0:b1, a0:a1], (160, 160), interpolation=cv2.INTER_CUBIC)
            p2 = clean[b0:b1, a0:a1].copy()
            cv2.polylines(p2, [(poly - [a0, b0]).round().astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
            p2 = cv2.resize(p2, (160, 160), interpolation=cv2.INTER_CUBIC)
            tile = np.full((178, 324, 3), 255, np.uint8); tile[18:, :160] = p1; tile[18:, 164:] = p2
            cv2.putText(tile, Path(im["file_name"]).stem[6:], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            tiles.append(tile)
        cv2.imwrite(str(out / im["file_name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    per = 6 * 8
    while len(tiles) % 6: tiles.append(np.full((178, 324, 3), 255, np.uint8))
    for k in range(0, len(tiles), per):
        ch = tiles[k:k + per]
        rows = [np.hstack(ch[i:i + 6]) for i in range(0, len(ch), 6)]
        cv2.imwrite(str(AUG / "preview" / f"sheet_{sp}_{k // per}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    (AUG / "preview").mkdir(exist_ok=True)
    lines = ["| split | 类别 | 原框数 | 新增框数 | 合并后框数 | 原图片数(含该类) | 新增图片数 | 合并后图片数 |",
             "|---|---|---|---|---|---|---|---|"]
    allerr = []
    for sp in SPLITS:
        errs, g, by = check_split(sp)
        allerr += errs
        ob, oi, on = counts(coco(SRC, sp))
        nb, ni, nn = counts(g)
        for c in range(3):
            lines.append(f"| {sp} | {CLASSES[c]} | {ob[c]} | {nb[c]} | {ob[c] + nb[c]} | {oi[c]} | {ni[c]} | {oi[c] + ni[c]} |")
        lines.append(f"| {sp} | 全部图片 | | | | {on} | {nn} | {on + nn} |")
        ok = nb[1] == ob[1] and ni[1] == oi[1] and nb[0] == nb[2] == 0
        print(sp, "coating_detachment boxes", ob[1], "->", ob[1] + nb[1], "images", oi[1], "->", oi[1] + ni[1],
              "OK" if ok else "MISMATCH")
        if not ok:
            allerr.append(f"{sp}: counts do not double")
        draw(sp, g, by)
    table = "\n".join(lines)
    print(table)
    print("errors:", len(allerr)); [print(" ", e) for e in allerr[:30]]
    rows = list(csv.DictReader(open(AUG / "file_mapping.csv", encoding="utf-8")))
    (AUG / "README.md").write_text(f"""# blade_defect_det_cd_aigen

AI 融合生成的 coating_detachment（涂层脱落）扩充集，由 `../build_cd_aigen.py` 生成，**尚未合并**进 `../blade_defect_det`。

## 方法
1. 从各划分的真实涂层脱落标注中提取缺陷（掩膜 + 相对于无缺陷背景的亮度比），人工挑选典型样本（`selection/selected.json`，
   train {len(json.loads((AUG / 'selection/selected.json').read_text())['train'])} 个 / val 7 个 / test 15 个），划分之间互不共用。
2. 形态变换：长度 ×0.6–1.5，宽度独立 ×0.5–1.6，剪切 ±0.25，弹性形变 0–8%，膨胀/腐蚀，翻转，任意旋转，对比增益 0.8–1.15。
3. 放置到 `zipdata/self/images/正常图像` 中已审核的正常叶片图（随机裁剪/翻转，只放在叶片掩膜内，背景按划分隔离）。
4. AI 融合：以缺陷为中心取上下文窗口放大到 1024，用本地 SDXL Inpainting（strength 0.5）重绘缺陷**边界带**，
   缺陷内部保留真实纹理，由模型生成自然的剥落边缘、光照和过渡；再匹配传感器噪声后羽化回贴。
   每个缺陷生成 3 个候选，自动选形状保持度（IoU）和可见度最好的，IoU<0.55 或不可见的直接丢弃重来。
5. 标注：用融合结果与原背景的色差重新求缺陷区域，取最小外接旋转框（×1.06+3px），同时写出 YOLO / YOLO-OBB / COCO / LabelMe。

每张含 coating_detachment 的原图对应一张合成图（`cdgen_<原图名>.jpg`），放入相同数量的 coating_detachment（不含其它类别），
因此每个划分该类的框数和图片数都恰好翻倍，其它类别不变。

## 统计
{table}

共 {len(rows)} 个合成缺陷。

## 目录
- `images/ labels/ labels_obb/ labelme/ annotations/`：与 blade_defect_det 相同格式
- `file_mapping.csv`：每个合成框的来源原图、背景图、裁剪窗口、所用缺陷模板与全部变换/扩散参数
- `vis/{{split}}/`：画了标注框的整图；`preview/sheet_*.jpg`：缺陷放大图（左：无框，右：带框）
- `preview/pairs/`：每个缺陷的 背景 | 粗合成 | AI 融合 对比
- `selection/`：候选缺陷拼图与选择结果
""", encoding="utf-8")


if __name__ == "__main__":
    main()
