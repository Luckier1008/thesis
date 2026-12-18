"""Convert the LabelMe datasets in datasets/datasets into a standard object-detection dataset.

Output (blade_defect_det/):
  images/{train,val,test}/*.jpg|png   ASCII file names
  labels/{train,val,test}/*.txt       YOLO: cls cx cy w h (normalised, axis-aligned box)
  labels_obb/{train,val,test}/*.txt   YOLO-OBB: cls x1 y1 ... x4 y4 (normalised, the original rotated box)
  annotations/instances_{split}.json  COCO (axis-aligned bbox + rotated box as segmentation polygon)
  data.yaml, classes.txt, file_mapping.csv, README.md
"""
import csv, json, random, shutil
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path("/home/cw0032/thesis/datasets/datasets")
OUT = Path("/home/cw0032/thesis/datasets/blade_defect_det")
SETS = {"块状印记": "blocky", "细长印记": "slender"}
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
LABEL_MAP = {"Leading Edge Erosion": 0, "Coating Detachment": 1, "crack": 2}
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42


def load_items():
    items = []
    for cn, en in SETS.items():
        for jf in sorted((SRC / cn).glob("*.json")):
            j = json.loads(jf.read_text(encoding="utf-8"))
            objs = []
            for s in j["shapes"]:
                if s["label"] not in LABEL_MAP:
                    raise ValueError(f"unknown label {s['label']!r} in {jf}")
                objs.append((LABEL_MAP[s["label"]], [tuple(map(float, p)) for p in s["points"]]))
            items.append(dict(src_set=cn, set=en, json=jf, img=SRC / cn / j["imagePath"],
                              w=j["imageWidth"], h=j["imageHeight"], objs=objs))
    return items


def split(items):
    """Stratified by (source set, rarest class in image) so every split gets each class."""
    freq = Counter(c for it in items for c, _ in it["objs"])
    groups = defaultdict(list)
    for it in items:
        rare = min({c for c, _ in it["objs"]}, key=lambda c: freq[c])
        groups[(it["set"], rare)].append(it)
    rng = random.Random(SEED)
    for key in sorted(groups):
        g = groups[key]; rng.shuffle(g); n = len(g)
        n_val = round(n * RATIOS["val"]); n_test = round(n * RATIOS["test"])
        if n >= 3:  # keep at least one in val/test when the group allows it
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for i, it in enumerate(g):
            it["split"] = "val" if i < n_val else "test" if i < n_val + n_test else "train"


def clip(v, hi):
    return min(max(v, 0.0), hi)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; remove it first")
    items = load_items(); split(items)
    counters = defaultdict(int)
    coco = {s: dict(images=[], annotations=[], categories=[
        dict(id=i, name=n, supercategory="defect") for i, n in enumerate(CLASSES)]) for s in RATIOS}
    ann_id = defaultdict(int)
    rows = []
    for it in sorted(items, key=lambda x: (x["set"], x["json"].name)):
        counters[it["set"]] += 1
        sp, W, H = it["split"], it["w"], it["h"]
        name = f"{it['set']}_{counters[it['set']]:04d}"
        ext = it["img"].suffix.lower().replace(".jpeg", ".jpg")
        for d in ("images", "labels", "labels_obb"):
            (OUT / d / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["img"], OUT / "images" / sp / f"{name}{ext}")
        yolo, obb = [], []
        img_id = len(coco[sp]["images"])
        coco[sp]["images"].append(dict(id=img_id, file_name=f"{name}{ext}", width=W, height=H))
        for c, pts in it["objs"]:
            pts = [(clip(x, W), clip(y, H)) for x, y in pts]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            yolo.append(f"{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
            obb.append(f"{c} " + " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in pts))
            coco[sp]["annotations"].append(dict(
                id=ann_id[sp], image_id=img_id, category_id=c, iscrowd=0,
                bbox=[round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                area=round((x1 - x0) * (y1 - y0), 2),
                segmentation=[[round(v, 2) for p in pts for v in p]]))
            ann_id[sp] += 1
        (OUT / "labels" / sp / f"{name}.txt").write_text("\n".join(yolo) + "\n")
        (OUT / "labels_obb" / sp / f"{name}.txt").write_text("\n".join(obb) + "\n")
        rows.append([f"{name}{ext}", sp, it["src_set"], it["img"].name, len(it["objs"])])
    (OUT / "annotations").mkdir()
    for sp, d in coco.items():
        (OUT / "annotations" / f"instances_{sp}.json").write_text(json.dumps(d, ensure_ascii=False))
    (OUT / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml = f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n"
    (OUT / "data.yaml").write_text(yaml)
    (OUT / "data_obb.yaml").write_text(yaml.replace("path:", "# rename labels_obb -> labels to train YOLO-OBB\npath:"))
    with open(OUT / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "split", "source_folder", "source_file", "num_boxes"]); w.writerows(rows)
    print("done", len(rows), "images")


if __name__ == "__main__":
    main()
