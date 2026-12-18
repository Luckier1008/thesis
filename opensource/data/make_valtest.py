"""Merge blade_defect_det val + test into one evaluation set (original dataset untouched).

Writes code/data/blade_valtest/{instances_valtest.json, data_valtest.yaml}.
COCO file_name becomes 'val/x.jpg' / 'test/x.jpg' so img_folder = <dataset>/images.
"""
import collections, json
from pathlib import Path

DS = Path("/home/cw0032/thesis/datasets/blade_defect_det")
OUT = Path(__file__).resolve().parent / "blade_valtest"
OUT.mkdir(exist_ok=True)

merged = {"images": [], "annotations": [], "categories": None}
for split in ("val", "test"):
    d = json.loads((DS / f"annotations/instances_{split}.json").read_text())
    merged["categories"] = merged["categories"] or d["categories"]
    assert d["categories"] == merged["categories"]
    remap = {}
    for im in d["images"]:
        remap[im["id"]] = len(merged["images"])
        merged["images"].append({**im, "id": remap[im["id"]], "file_name": f"{split}/{im['file_name']}"})
    for a in d["annotations"]:
        merged["annotations"].append({**a, "id": len(merged["annotations"]), "image_id": remap[a["image_id"]]})

(OUT / "instances_valtest.json").write_text(json.dumps(merged))
(OUT / "data_valtest.yaml").write_text(f"""# train = original train split; val = val + test merged (70 images)
path: {DS}
train: images/train
val:
  - images/val
  - images/test

names:
  0: leading_edge_erosion
  1: coating_detachment
  2: crack
""")
cnt = collections.Counter(a["category_id"] for a in merged["annotations"])
print(len(merged["images"]), "images,", len(merged["annotations"]), "boxes, per class", dict(sorted(cnt.items())))
