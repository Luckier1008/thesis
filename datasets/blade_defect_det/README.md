# blade_defect_det

Wind-turbine blade defect detection dataset, converted from the LabelMe data in `../datasets/` (块状印记 → `blocky_*`, 细长印记 → `slender_*`) by `../build_blade_defect_det.py`.

| id | class | train | val | total |
|---|---|---|---|---|
| 0 | leading_edge_erosion | 162 | 74 | 236 |
| 1 | coating_detachment | 292 | 136 | 428 |
| 2 | crack | 257 | 143 | 400 |
| | images | 459 | 166 | 625 |

Split 8:1:1, seed 42, stratified by source folder and rarest class in each image.

- `images/{split}/` images (original bytes, ASCII names)
- `labels/{split}/` YOLO HBB: `cls cx cy w h` (normalised), axis-aligned box enclosing the original rotated box
- `labels_obb/{split}/` YOLO-OBB: `cls x1 y1 x2 y2 x3 y3 x4 y4` (normalised), original rotated box
- `annotations/instances_{split}.json` COCO; `bbox` = axis-aligned box, `segmentation` = rotated box polygon
- `data.yaml` for Ultralytics YOLO; `file_mapping.csv` maps each file to its original name

## AI-blended coating_detachment expansion (`cdgen_*`)

Images named `cdgen_*.jpg` are synthetic: real coating_detachment defects from the same split were reshaped (length/width/shear/elastic/rotation) and blended into normal blade images with SDXL inpainting (`../build_cd_aigen.py`), then filtered and box-corrected by hand in LabelMe and merged by `../merge_cd_aigen.py`. Defects and backgrounds are not shared across splits. They contain only class 1. Pre-merge annotations are backed up in `../blade_defect_det_backup_pre_cd_aigen/`.

| split | added images | added boxes |
|---|---|---|
| train | 86 | 107 |
| val | 12 | 13 |
| test | 8 | 17 |

## AI-blended crack expansion (`crackgen_*`)

Images named `crackgen_*.jpg` are synthetic: real crack templates from the same split were reshaped (length/width/shear/elastic/morphology) and placed on normal blade images, then blended with SDXL inpainting (`../build_crack_aigen.py`). Boxes were corrected by hand in LabelMe; residual marks and dirt in hand-marked regions were removed with LaMa + SDXL inpainting (`../repair_crack_cover.py`), so only the labelled cracks remain. Merged by `../merge_crack_aigen.py`. Templates and backgrounds are not shared across splits. They contain only class 2. Pre-merge annotations are backed up in `../blade_defect_det_backup_pre_crack_aigen/`.

| split | added images | added boxes |
|---|---|---|
| train | 66 | 106 |
| val | 10 | 21 |
| test | 10 | 15 |

## AI-blended multi-defect expansion (`mixgen_*`)

Images named `mixgen_*.jpg` contain two or three defect classes. Each starts from a host image of the same split (any image, incl. earlier synthetic ones) and keeps its defects and boxes; defects of the missing classes are taken from one or two other images of the same split, reshaped and blended onto the host blade with SDXL inpainting, placed by class (erosion along the leading edge, cracks mostly transverse, coating detachment anywhere on the blade), never over the host's defects, with sharpness matched to the host (`../build_mixgen.py`). Reviewed in LabelMe and merged by `../merge_mixgen.py`. Hosts and donors are not shared across splits. Pre-merge annotations are backed up in `../blade_defect_det_backup_pre_mixgen/`.

| split | added images | added boxes | images with >= 2 classes |
|---|---|---|---|
| train | 24 | 71 | 4 → 24 |

## Train-set LabelMe review (2026-12-15)

All train images were checked by hand in LabelMe (`../blade_defect_det_train_labelme_check/`); boxes were moved, resized, relabelled, added or deleted where needed, and the train labels, OBB labels, COCO json and `num_boxes` in `file_mapping.csv` were aligned to it by `../sync_train_labelme_check.py`. val and test are unchanged. Pre-review annotations are backed up in `../blade_defect_det_backup_pre_train_review/`.

- images changed: 50; train boxes 705 → 711
- leading_edge_erosion: 162 → 162
- coating_detachment: 291 → 292
- crack: 252 → 257
- train images with >= 2 classes: 24 → 27
- no defect left (kept as background images, empty label file): blocky_0021.jpg

## AI-blended multi-defect expansion of val / test (`mixgen_*`, second batch)

Val / test images named `mixgen_*.jpg` contain two or three defect classes. Leading-edge erosion is never pasted: every such image with erosion is an existing erosion image of the split (erosion pixels and boxes unchanged, other crop / flip), to which coating detachment and / or cracks are added; the other images combine coating detachment and cracks. New defects keep clear of the leading-edge line through every erosion box, of the blade edges and of existing marks; on blades seen edge-on only cracks are added. Blade masks of the erosion images were drawn by hand and refined with GrabCut (`../build_mixgen_lee.py`). Reviewed / relabelled in LabelMe and merged by `../merge_mixgen.py val test --vt`. Pre-merge annotations are backed up in `../blade_defect_det_backup_pre_mixgen_vt/`.

| split | added images | added boxes | images with >= 2 classes |
|---|---|---|---|
| val | 30 | 92 | 1 → 31 |
| test | 26 | 82 | 1 → 27 |

## val and test merged

The former test split (79 images) was folded into `val` by `../merge_val_test.py`; there is no test split any more (the `test:` entry was removed from `data.yaml` / `data_obb.yaml`, and `split` in `file_mapping.csv` now reads `val` for those images). Sections above that mention test describe the history of those images. Pre-merge state (annotations, labels, yaml, file_mapping.csv, README, list of moved images) is backed up in `../blade_defect_det_backup_pre_val_test_merge/`.

## Val-set LabelMe review (2026-12-15)

All val images were checked by hand in LabelMe (`../blade_defect_det_val_labelme_check/`); boxes were moved, resized, relabelled, added or deleted where needed, and the val labels, OBB labels, COCO json and `num_boxes` in `file_mapping.csv` were aligned to it by `../sync_train_labelme_check.py --val`. Other splits are unchanged. Pre-review annotations are backed up in `../blade_defect_det_backup_pre_val_review/`.

- images changed: 11; val boxes 353 → 353
- leading_edge_erosion: 74 → 74
- coating_detachment: 136 → 136
- crack: 143 → 143
- val images with >= 2 classes: 58 → 58
