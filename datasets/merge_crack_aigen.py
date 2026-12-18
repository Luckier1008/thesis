"""Merge the reviewed AI-blended crack images into blade_defect_det.

Source of truth: blade_defect_det_crack_aigen/labelme_view/{split}/ (images + LabelMe json,
boxes edited by hand, marks/dirt in hand-drawn `cover` boxes removed by repair_crack_cover.py). Labels are rebuilt from those json files with the same
conversion as build_blade_defect_det.py. The original annotations, file_mapping.csv and
README.md are backed up first.

Run with: /home/cw0032/thesis/.venv-inpaint/bin/python merge_crack_aigen.py
"""
import csv, json, re, shutil
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
DST = ROOT / "blade_defect_det"
GEN = ROOT / "blade_defect_det_crack_aigen"
VIEW = GEN / "labelme_view"
BAK = ROOT / "blade_defect_det_backup_pre_crack_aigen"
SPLITS = ("train", "val", "test")
LABEL_MAP = {"Leading Edge Erosion": 0, "Coating Detachment": 1, "crack": 2}
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]


def clip(v, hi):
    return min(max(v, 0.0), hi)


def count(split):
    """Boxes per class and images in DST for one split, read from YOLO labels."""
    boxes, imgs = Counter(), 0
    for f in (DST / "labels" / split).glob("*.txt"):
        imgs += 1
        for ln in f.read_text().split("\n"):
            if ln.strip():
                boxes[int(ln.split()[0])] += 1
    return boxes, imgs


def main():
    if any(next((DST / "images" / sp).glob("crackgen_*"), None) for sp in SPLITS):
        raise SystemExit("crackgen_* images already in blade_defect_det; merge was done before")
    if BAK.exists():
        raise SystemExit(f"{BAK} exists; remove it first")

    # base image per generated file, from the generator's mapping
    base = {}
    with open(GEN / "file_mapping.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            base.setdefault(r["file"], (r["composition_of"], r["base"]))

    # collect and validate everything before touching DST
    items = {sp: [] for sp in SPLITS}
    for sp in SPLITS:
        for jf in sorted((VIEW / sp).glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            img = VIEW / sp / d["imagePath"]
            if not img.exists():
                raise SystemExit(f"missing image for {jf}")
            H, W = cv2.imread(str(img), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
            if abs(W - d["imageWidth"] / 2) > 1 or abs(H - d["imageHeight"] / 2) > 1:
                raise SystemExit(f"size mismatch {jf}")
            objs = []
            for s in d["shapes"]:
                if s["label"] not in LABEL_MAP or len(s["points"]) != 4:
                    raise SystemExit(f"bad shape in {jf}: {s['label']} {len(s['points'])} pts")
                objs.append((LABEL_MAP[s["label"]], [tuple(map(float, p)) for p in s["points"]]))
            if not objs:
                raise SystemExit(f"no boxes in {jf}")
            items[sp].append(dict(img=img, name=img.stem, ext=img.suffix.lower(),
                                  W=d["imageWidth"], H=d["imageHeight"], objs=objs))

    before = {sp: count(sp) for sp in SPLITS}

    # backup
    BAK.mkdir()
    shutil.copytree(DST / "annotations", BAK / "annotations")
    for fn in ("file_mapping.csv", "README.md"):
        shutil.copy2(DST / fn, BAK / fn)

    rows = []
    for sp in SPLITS:
        cj = DST / "annotations" / f"instances_{sp}.json"
        coco = json.loads(cj.read_text(encoding="utf-8"))
        img_id = max((i["id"] for i in coco["images"]), default=-1) + 1
        ann_id = max((a["id"] for a in coco["annotations"]), default=-1) + 1
        for it in items[sp]:
            W, H, name, ext = it["W"], it["H"], it["name"], it["ext"]
            shutil.copy2(it["img"], DST / "images" / sp / f"{name}{ext}")
            yolo, obb = [], []
            coco["images"].append(dict(id=img_id, file_name=f"{name}{ext}", width=W, height=H))
            for c, pts in it["objs"]:
                pts = [(clip(x, W), clip(y, H)) for x, y in pts]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                yolo.append(f"{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
                obb.append(f"{c} " + " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in pts))
                coco["annotations"].append(dict(
                    id=ann_id, image_id=img_id, category_id=c, iscrowd=0,
                    bbox=[round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                    area=round((x1 - x0) * (y1 - y0), 2),
                    segmentation=[[round(v, 2) for p in pts for v in p]]))
                ann_id += 1
            img_id += 1
            (DST / "labels" / sp / f"{name}.txt").write_text("\n".join(yolo) + "\n")
            (DST / "labels_obb" / sp / f"{name}.txt").write_text("\n".join(obb) + "\n")
            comp, bg = base.get(f"{name}{ext}", ("", ""))
            rows.append([f"{name}{ext}", sp, "AI生成(crack_aigen)", f"{bg} (仿 {comp})", len(it["objs"])])
        cj.write_text(json.dumps(coco, ensure_ascii=False))

    with open(DST / "file_mapping.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    for c in (DST / "labels").glob("*.cache"):
        c.unlink()

    after = {sp: count(sp) for sp in SPLITS}

    # README: rewrite the class table and add a section on the merge
    tot = lambda d, k: sum(d[sp][0][k] for sp in SPLITS)
    lines = ["| id | class | train | val | test | total |", "|---|---|---|---|---|---|"]
    for i, n in enumerate(CLASSES):
        lines.append(f"| {i} | {n} | " + " | ".join(str(after[sp][0][i]) for sp in SPLITS) + f" | {tot(after, i)} |")
    lines.append("| | images | " + " | ".join(str(after[sp][1]) for sp in SPLITS)
                 + f" | {sum(after[sp][1] for sp in SPLITS)} |")
    readme = (DST / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"\| id \| class \|.*?\n\| \| images \|[^\n]*\n", "\n".join(lines) + "\n", readme, flags=re.S)
    gi = {sp: len(items[sp]) for sp in SPLITS}
    gb = {sp: sum(len(it["objs"]) for it in items[sp]) for sp in SPLITS}
    readme += (
        "\n## AI-blended crack expansion (`crackgen_*`)\n\n"
        "Images named `crackgen_*.jpg` are synthetic: real crack templates from the same split were reshaped "
        "(length/width/shear/elastic/morphology) and placed on normal blade images, then blended with SDXL "
        "inpainting (`../build_crack_aigen.py`). Boxes were corrected by hand in LabelMe; residual marks and dirt "
        "in hand-marked regions were removed with LaMa + SDXL inpainting (`../repair_crack_cover.py`), so only "
        "the labelled cracks remain. Merged by `../merge_crack_aigen.py`. Templates and backgrounds are not shared "
        "across splits. They contain only class 2. Pre-merge annotations are backed up in "
        "`../blade_defect_det_backup_pre_crack_aigen/`.\n\n"
        "| split | added images | added boxes |\n|---|---|---|\n"
        + "".join(f"| {sp} | {gi[sp]} | {gb[sp]} |\n" for sp in SPLITS))
    (DST / "README.md").write_text(readme, encoding="utf-8")

    for sp in SPLITS:
        print(sp, "before", dict(before[sp][0]), before[sp][1], "-> after", dict(after[sp][0]), after[sp][1],
              f"(+{gi[sp]} img, +{gb[sp]} box)")


if __name__ == "__main__":
    main()
