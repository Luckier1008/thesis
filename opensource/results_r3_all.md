# blade_defect_det (2026-12-15 version), all round-3 models: val split (166 images, 353 boxes)

COCO bbox metrics (%) from one COCOeval, input 1024, COCO-pretrained, 200 epochs, best-on-val checkpoint, seed 0.
AP ero/coat/crack = per-class AP50:95. AP_S/AP_M = COCO small (<32^2) / medium area ranges, IoU 0.5:0.95.
Last-50 = mean ± std of Ultralytics-val mAP50:95 over epochs 151-200 (different evaluator, compare within YOLO only).
Params = modules run in a deploy-mode forward. Latency = median, forward only, batch 1, 1024x1024, FP32, RTX 5070.
No held-out test split in this version, so these are val numbers of val-selected checkpoints.

| Model | mAP50 | mAP50:95 | mAP75 | AP_S | AP_M | AP50 ero | AP50 coat | AP50 crack | AP ero | AP coat | AP crack | Last-50 mAP50:95 | Params (M) | Latency (ms) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 78.8 | 45.4 | 51.1 | 36.9 | 43.8 | 68.5 | 84.3 | 83.5 | 38.4 | 45.8 | 52.1 | 44.8 ± 0.6 | 11.13 | 4.88 | 205 |
| YOLO26s | 82.0 | 48.1 | 50.6 | 39.2 | 47.0 | 77.3 | 88.4 | 80.4 | 43.5 | 48.1 | 52.7 | 46.9 ± 0.4 | 9.47 | 5.17 | 193 |
| YOLO26s-P2 | 79.0 | 44.8 | 44.7 | 41.5 | 43.4 | 70.2 | 86.2 | 80.5 | 40.3 | 43.5 | 50.5 | 43.2 ± 0.7 | 9.43 | 7.20 | 139 |
| YOLO26s-HSFPN | 81.3 | 46.7 | 48.2 | 42.1 | 44.3 | 74.3 | 87.6 | 81.8 | 41.0 | 45.7 | 53.5 | 45.8 ± 0.4 | 13.73 | 10.38 | 96 |
| YOLO26s-HSFPN-LFM | 82.3 | 47.8 | 48.4 | 43.3 | 44.4 | 73.8 | 90.7 | 82.5 | 40.1 | 48.7 | 54.7 | 46.5 ± 0.5 | 13.73 | 11.74 | 85 |
| YOLO26s-P2-HSFPN | 79.4 | 45.6 | 45.6 | 41.2 | 43.8 | 69.3 | 86.8 | 82.1 | 38.8 | 44.7 | 53.1 | 43.2 ± 0.8 | 13.90 | 19.90 | 50 |
| RT-DETRv2-S (R18) | 87.1 | 52.7 | 56.4 | 38.4 | 51.2 | 81.2 | 91.1 | 89.2 | 47.4 | 49.7 | 60.9 | - | 19.62 | 11.64 | 86 |
| D-FINE-S | 85.7 | 53.2 | 54.5 | 44.2 | 49.2 | 77.1 | 90.8 | 89.4 | 45.0 | 52.3 | 62.2 | - | 9.91 | 9.02 | 111 |
