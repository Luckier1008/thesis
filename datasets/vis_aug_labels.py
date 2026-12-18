"""Draw the labels of blade_defect_det_aug on its images -> blade_defect_det_aug/vis/{train,val,test}/.

Only the annotated (rotated) box of each defect is drawn, as a black line (1 px on images up to
2000 px, 2 px on larger ones so it stays visible). Nothing else is drawn.
Images keep their full resolution (JPEG quality 95) so the thin line does not cover the defect.
  python vis_aug_labels.py      (det-yolo env)
"""
import json
from pathlib import Path

import cv2
import numpy as np

AUG = Path("/home/cw0032/thesis/datasets/blade_defect_det_aug")

for sp in ["train", "val", "test"]:
    g = json.loads((AUG / f"annotations/instances_{sp}.json").read_text())
    by = {}
    for a in g["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    out = AUG / "vis" / sp
    out.mkdir(parents=True, exist_ok=True)
    for im in g["images"]:
        img = cv2.imread(str(AUG / "images" / sp / im["file_name"]))
        t = 1 if max(img.shape[:2]) <= 2000 else 2
        for a in by.get(im["id"], []):
            poly = np.array(a["segmentation"][0]).reshape(-1, 2).round().astype(np.int32)
            cv2.polylines(img, [poly], True, (0, 0, 0), t, cv2.LINE_AA)
        cv2.imwrite(str(out / im["file_name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(sp, len(g["images"]), "->", out)
