"""Merge the reviewed multi-defect images (mixgen_*) into blade_defect_det.

Source of truth: blade_defect_det_mixgen/labelme_view/{split}/ (images + LabelMe json, reviewed / boxes edited by
hand). Labels are rebuilt from those json files with the same conversion as merge_crack_aigen.py. The original
annotations, file_mapping.csv and README.md are backed up first.

Run with: /home/cw0032/thesis/.venv-inpaint/bin/python merge_mixgen.py
"""
import csv, json, re, shutil, sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
DST = ROOT / "blade_defect_det"
SPLITS = ("train", "val", "test")
MERGE = tuple(a for a in sys.argv[1:] if a in SPLITS) or SPLITS  # e.g. `merge_mixgen.py train`
# `merge_mixgen.py val test --vt`: second batch (val / test, erosion only from real erosion images)
VT = "--vt" in sys.argv
GEN = ROOT / ("blade_defect_det_mixgen_vt" if VT else "blade_defect_det_mixgen")
VIEW = GEN / "labelme_view"
BAK = ROOT / ("blade_defect_det_backup_pre_mixgen_vt" if VT else "blade_defect_det_backup_pre_mixgen")
LABEL_MAP = {"Leading Edge Erosion": 0, "Coating Detachment": 1, "crack": 2}
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]


def clip(v, hi):
    return min(max(v, 0.0), hi)


def count(split):
    """Boxes per class, images, and images with >= 2 classes in DST for one split, from YOLO labels."""
    boxes, imgs, multi = Counter(), 0, 0
    for f in (DST / "labels" / split).glob("*.txt"):
        imgs += 1
        cl = [int(ln.split()[0]) for ln in f.read_text().split("\n") if ln.strip()]
        boxes.update(cl)
        multi += len(set(cl)) >= 2
    return boxes, imgs, multi


def main():
    if any(next((DST / "images" / sp).glob("mixgen_*"), None) for sp in MERGE):
        raise SystemExit("mixgen_* images already in blade_defect_det; merge was done before")
    if BAK.exists():
        raise SystemExit(f"{BAK} exists; remove it first")

    host = {}
    for sp in SPLITS:
        mp = GEN / f"file_mapping_{sp}.csv"
        if mp.exists():
            for r in csv.DictReader(open(mp, encoding="utf-8")):
                host[r["file"]] = (r["host"], r["added"])

    items = {sp: [] for sp in SPLITS}
    for sp in MERGE:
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
            if len({c for c, _ in objs}) < 2:  # labels edited by hand in LabelMe are the source of truth
                print(f"note: {jf.name} has a single class after review")
            items[sp].append(dict(img=img, name=img.stem, ext=img.suffix.lower(),
                                  W=d["imageWidth"], H=d["imageHeight"], objs=objs))

    before = {sp: count(sp) for sp in SPLITS}

    BAK.mkdir()
    shutil.copytree(DST / "annotations", BAK / "annotations")
    for fn in ("file_mapping.csv", "README.md"):
        shutil.copy2(DST / fn, BAK / fn)

    rows = []
    for sp in MERGE:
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
            h, added = host.get(f"{name}{ext}", ("", ""))
            rows.append([f"{name}{ext}", sp, "AI生成(multi_aigen)", f"{h} + {added}", len(it["objs"])])
        cj.write_text(json.dumps(coco, ensure_ascii=False))

    with open(DST / "file_mapping.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    for c in (DST / "labels").glob("*.cache"):
        c.unlink()

    after = {sp: count(sp) for sp in SPLITS}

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
    if VT:
        readme += (
            "\n## AI-blended multi-defect expansion of val / test (`mixgen_*`, second batch)\n\n"
            "Val / test images named `mixgen_*.jpg` contain two or three defect classes. Leading-edge erosion is never "
            "pasted: every such image with erosion is an existing erosion image of the split (erosion pixels and boxes "
            "unchanged, other crop / flip), to which coating detachment and / or cracks are added; the other images "
            "combine coating detachment and cracks. New defects keep clear of the leading-edge line through every "
            "erosion box, of the blade edges and of existing marks; on blades seen edge-on only cracks are added. "
            "Blade masks of the erosion images were drawn by hand and refined with GrabCut (`../build_mixgen_lee.py`). "
            "Reviewed / relabelled in LabelMe and merged by `../merge_mixgen.py val test --vt`. Pre-merge annotations "
            "are backed up in `../blade_defect_det_backup_pre_mixgen_vt/`.\n\n"
            "| split | added images | added boxes | images with >= 2 classes |\n|---|---|---|---|\n"
            + "".join(f"| {sp} | {gi[sp]} | {gb[sp]} | {before[sp][2]} → {after[sp][2]} |\n" for sp in MERGE))
    else:
      readme += (
        "\n## AI-blended multi-defect expansion (`mixgen_*`)\n\n"
        "Images named `mixgen_*.jpg` contain two or three defect classes. Each starts from a host image of the same "
        "split (any image, incl. earlier synthetic ones) and keeps its defects and boxes; defects of the missing "
        "classes are taken from one or two other images of the same split, reshaped and blended onto the host blade "
        "with SDXL inpainting, placed by class (erosion along the leading edge, cracks mostly transverse, coating "
        "detachment anywhere on the blade), never over the host's defects, with sharpness matched to the host "
        "(`../build_mixgen.py`). Reviewed in LabelMe and merged by `../merge_mixgen.py`. Hosts and donors are not "
        "shared across splits. Pre-merge annotations are backed up in `../blade_defect_det_backup_pre_mixgen/`.\n\n"
        "| split | added images | added boxes | images with >= 2 classes |\n|---|---|---|---|\n"
        + "".join(f"| {sp} | {gi[sp]} | {gb[sp]} | {before[sp][2]} → {after[sp][2]} |\n" for sp in MERGE))
    (DST / "README.md").write_text(readme, encoding="utf-8")

    for sp in SPLITS:
        print(sp, "before", dict(before[sp][0]), before[sp][1], "-> after", dict(after[sp][0]), after[sp][1],
              f"(+{gi[sp]} img, +{gb[sp]} box, multi-class {before[sp][2]} -> {after[sp][2]})")


if __name__ == "__main__":
    main()
