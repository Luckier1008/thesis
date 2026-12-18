# blade_defect_det (2026-12-15 version) — val split (166 images, 353 boxes)

COCO bbox metrics (%), input 1024, COCO-pretrained, 200 epochs, trained on train (459 images),
best-on-val checkpoint evaluated on val. There is no held-out test split in this version.
Params / latency from round 1 (same architectures): forward only, batch 1, 1024x1024, FP32, RTX 5070.

| Model | mAP50 | mAP50:95 | mAP75 | AP50 erosion | AP50 coating | AP50 crack | Params (M) | Latency (ms) | FPS |
|---|---|---|---|---|---|---|---|---|---|
| D-FINE-S | 85.7 | 53.2 | 54.5 | 77.1 | 90.8 | 89.4 | 10.18 | 8.66 | 115.4 |
| RT-DETRv2-S (R18) | 87.1 | 52.7 | 56.4 | 81.2 | 91.1 | 89.2 | 21.86 | 10.98 | 91.1 |
| YOLOv8s | 78.8 | 45.4 | 51.1 | 68.5 | 84.3 | 83.5 | 11.14 | 4.84 | 206.7 |
| YOLO26s | 82.0 | 48.1 | 50.6 | 77.3 | 88.4 | 80.4 | 9.95 | 6.11 | 163.7 |
