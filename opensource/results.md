# blade_defect_det — test split (35 images, 56 boxes)

COCO bbox metrics (%), input 1024, COCO-pretrained, 200 epochs, best-on-val checkpoint.
Latency: forward only, batch 1, 1024x1024, FP32, RTX 5070 (no NMS / post-processing).

| Model | mAP50 | mAP50:95 | mAP75 | AP50 erosion | AP50 coating | AP50 crack | Params (M) | Latency (ms) | FPS |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 83.5 | 49.1 | 51.6 | 75.4 | 86.2 | 88.9 | 11.14 | 4.84 | 206.7 |
| YOLO26s | 83.3 | 49.4 | 46.1 | 74.5 | 79.9 | 95.6 | 9.95 | 6.11 | 163.7 |
| RT-DETRv2-S (R18) | 93.4 | 59.2 | 58.1 | 88.5 | 91.8 | 100.0 | 21.86 | 10.98 | 91.1 |
| D-FINE-S | 90.6 | 57.5 | 61.8 | 84.4 | 89.3 | 97.9 | 10.18 | 8.66 | 115.4 |
