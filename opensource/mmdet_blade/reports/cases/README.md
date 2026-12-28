# 验证集误检与漏检

置信度 0.25，同类 IoU 至少 0.5。误检原因按照与最近标注框的最大 IoU 归类。IoU 小于 0.1 视为几乎无重叠，0.1 至 0.5 之间归为定位偏差。该分类只描述框的匹配关系。

| 模型 | 漏检侵蚀 | 漏检涂层 | 漏检裂纹 | 重复检测 | 类别混淆 | 定位偏差 | 几乎无重叠 |
|---|---|---|---|---|---|---|---|
| YOLO26s | 18 | 22 | 30 | 2 | 4 | 17 | 37 |
| RTMDet-S | 16 | 9 | 17 | 10 | 30 | 40 | 209 |
| YOLOX-S | 18 | 16 | 18 | 4 | 8 | 21 | 45 |
| GFL | 22 | 17 | 21 | 5 | 12 | 24 | 44 |
| Faster R-CNN | 32 | 29 | 22 | 1 | 19 | 21 | 39 |
| Cascade R-CNN | 25 | 26 | 19 | 0 | 9 | 15 | 27 |
| Deformable DETR | 24 | 22 | 22 | 2 | 22 | 18 | 28 |
| YOLOv8s | 23 | 25 | 28 | 2 | 5 | 23 | 42 |
| RT-DETRv2-S | 16 | 19 | 11 | 7 | 34 | 12 | 63 |
| D-FINE-S | 19 | 17 | 19 | 6 | 18 | 24 | 69 |

## 同图对比

原始图和含合成缺陷的图各选三张，按缺陷类别分别选择基线漏检较多的图像，并另选一张基线误检较多的图像。并列时使用最小图片编号。绿框为正确检出，红框为误检，橙框为漏检，蓝框为人工标注。

- [blocky_0003.jpg](real_1.jpg)　YOLO26s 漏检 2 个，误检 1 个。
- [blocky_0107.jpg](real_2.jpg)　YOLO26s 漏检 2 个，误检 0 个。
- [slender_0005.png](real_3.jpg)　YOLO26s 漏检 3 个，误检 0 个。
- [slender_0009.jpg](real_4.jpg)　YOLO26s 漏检 3 个，误检 3 个。
- [mixgen_blocky_0003.jpg](synthetic_1.jpg)　YOLO26s 漏检 4 个，误检 1 个。
- [cdgen_blocky_0199.jpg](synthetic_2.jpg)　YOLO26s 漏检 1 个，误检 0 个。
- [mixgen_blocky_0022_1.jpg](synthetic_3.jpg)　YOLO26s 漏检 3 个，误检 1 个。
- [mixgen_cdgen_blocky_0107.jpg](synthetic_4.jpg)　YOLO26s 漏检 2 个，误检 6 个。
