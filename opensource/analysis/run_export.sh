#!/bin/bash
cd /home/cw0032/thesis/code
C=$HOME/miniconda3/envs
for s in valtest train; do
 for m in yolov8s yolo26s; do $C/det-yolo/bin/python analysis/export_preds.py --kind yolo --weights ultralytics/runs/blade_vt/$m/weights/last.pt --split $s --out analysis/preds/${m}_$s.json; done
 $C/det-rtdetr/bin/python analysis/export_preds.py --kind rtdetr --weights RT-DETR/rtdetrv2_pytorch/output/blade_vt/rtdetrv2_r18vd/last.pth --config RT-DETR/rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_r18vd_blade_vt.yml --split $s --out analysis/preds/rtdetr_$s.json
 $C/det-dfine/bin/python analysis/export_preds.py --kind dfine --weights D-FINE/output/blade_vt/dfine_hgnetv2_s/last.pth --config D-FINE/configs/dfine/custom/dfine_hgnetv2_s_blade_vt.yml --split $s --out analysis/preds/dfine_$s.json
done
echo EXPORT DONE
