"""Fold the test split of blade_defect_det into val (one evaluation split, still called `val`).

Moves images / labels / labels_obb of test into val, appends the test COCO images and annotations to
instances_val.json with new ids, relabels the split column of file_mapping.csv, drops `test:` from the yaml files and
updates README.md. Annotations, labels, yaml, file_mapping.csv, README.md and the list of moved images are backed up
first in ../blade_defect_det_backup_pre_val_test_merge/.

Run with: python3 merge_val_test.py
"""
import csv, json, re, shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DST = ROOT / "blade_defect_det"
BAK = ROOT / "blade_defect_det_backup_pre_val_test_merge"
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]


def main():
    if not (DST / "images" / "test").exists():
        raise SystemExit("no test split; merge was done before")
    if BAK.exists():
        raise SystemExit(f"{BAK} exists; remove it first")
    for d in ("images", "labels", "labels_obb"):
        v = {p.stem for p in (DST / d / "val").iterdir()}
        t = {p.stem for p in (DST / d / "test").iterdir()}
        if v & t:
            raise SystemExit(f"name clash in {d}: {sorted(v & t)[:5]}")

    BAK.mkdir()
    for d in ("annotations", "labels", "labels_obb"):
        shutil.copytree(DST / d, BAK / d)
    for fn in ("file_mapping.csv", "README.md", "data.yaml", "data_obb.yaml"):
        shutil.copy2(DST / fn, BAK / fn)
    moved = sorted(p.name for p in (DST / "images" / "test").iterdir())
    (BAK / "test_images_moved_to_val.txt").write_text("\n".join(moved) + "\n", encoding="utf-8")

    # COCO
    cv = json.loads((DST / "annotations" / "instances_val.json").read_text(encoding="utf-8"))
    ct = json.loads((DST / "annotations" / "instances_test.json").read_text(encoding="utf-8"))
    img_id = max((i["id"] for i in cv["images"]), default=-1) + 1
    ann_id = max((a["id"] for a in cv["annotations"]), default=-1) + 1
    remap = {}
    for im in ct["images"]:
        remap[im["id"]] = img_id
        cv["images"].append(dict(im, id=img_id)); img_id += 1
    for a in ct["annotations"]:
        cv["annotations"].append(dict(a, id=ann_id, image_id=remap[a["image_id"]])); ann_id += 1
    (DST / "annotations" / "instances_val.json").write_text(json.dumps(cv, ensure_ascii=False))
    (DST / "annotations" / "instances_test.json").unlink()

    # files
    for d in ("images", "labels", "labels_obb"):
        for p in sorted((DST / d / "test").iterdir()):
            if p.suffix == ".cache":
                p.unlink(); continue
            shutil.move(str(p), DST / d / "val" / p.name)
        (DST / d / "test").rmdir()
    for c in (DST / "labels").glob("*.cache"):
        c.unlink()

    # file_mapping.csv: split column
    rows = list(csv.reader(open(DST / "file_mapping.csv", encoding="utf-8")))
    si = rows[0].index("split")
    for r in rows[1:]:
        if len(r) > si and r[si] == "test":
            r[si] = "val"
    with open(DST / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    for fn in ("data.yaml", "data_obb.yaml"):
        p = DST / fn
        p.write_text(re.sub(r"(?m)^test:.*\n", "", p.read_text(encoding="utf-8")), encoding="utf-8")

    # README
    cnt = {}
    for sp in ("train", "val"):
        c, n = Counter(), 0
        for f in (DST / "labels" / sp).glob("*.txt"):
            n += 1
            c.update(int(l.split()[0]) for l in f.read_text().split("\n") if l.strip())
        cnt[sp] = (c, n)
    lines = ["| id | class | train | val | total |", "|---|---|---|---|---|"]
    for i, name in enumerate(CLASSES):
        lines.append(f"| {i} | {name} | {cnt['train'][0][i]} | {cnt['val'][0][i]} | "
                     f"{cnt['train'][0][i] + cnt['val'][0][i]} |")
    lines.append(f"| | images | {cnt['train'][1]} | {cnt['val'][1]} | {cnt['train'][1] + cnt['val'][1]} |")
    readme = (DST / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"\| id \| class \|.*?\n\| \| images \|[^\n]*\n", "\n".join(lines) + "\n", readme, flags=re.S)
    readme += (
        "\n## val and test merged\n\n"
        f"The former test split ({len(moved)} images) was folded into `val` by `../merge_val_test.py`; there is no "
        "test split any more (the `test:` entry was removed from `data.yaml` / `data_obb.yaml`, and `split` in "
        "`file_mapping.csv` now reads `val` for those images). Sections above that mention test describe the "
        "history of those images. Pre-merge state (annotations, labels, yaml, file_mapping.csv, README, list of "
        "moved images) is backed up in `../blade_defect_det_backup_pre_val_test_merge/`.\n")
    (DST / "README.md").write_text(readme, encoding="utf-8")

    for sp in ("train", "val"):
        print(sp, cnt[sp][1], "images", dict(sorted(cnt[sp][0].items())), sum(cnt[sp][0].values()), "boxes")


if __name__ == "__main__":
    main()
