#!/usr/bin/env bash
# After run_all.sh: export YOLO test predictions, benchmark all 4 models, build results.md
CODE=/home/cw0032/thesis/code; cd $CODE
source /home/cw0032/miniconda3/etc/profile.d/conda.sh
: > logs/bench.jsonl
conda activate det-yolo
for m in yolov8s yolo26s; do
  python yolo_coco_pred.py --weights ultralytics/runs/blade/$m/weights/best.pt --out ultralytics/runs/blade/${m}_test/coco_dets.json
  python benchmark.py --kind yolo --weights ultralytics/runs/blade/$m/weights/best.pt | tail -n 1 >> logs/bench.jsonl
done
conda activate det-rtdetr
R=RT-DETR/rtdetrv2_pytorch
python benchmark.py --kind rtdetr --config configs/rtdetrv2/rtdetrv2_r18vd_blade.yml --weights $CODE/$R/output/blade/rtdetrv2_r18vd/best.pth | tail -n 1 >> logs/bench.jsonl
conda activate det-dfine
B=$CODE/D-FINE/output/blade/dfine_hgnetv2_s/best_stg2.pth; [ -f $B ] || B=$CODE/D-FINE/output/blade/dfine_hgnetv2_s/best_stg1.pth
python benchmark.py --kind dfine --config configs/dfine/custom/dfine_hgnetv2_s_blade.yml --weights $B | tail -n 1 >> logs/bench.jsonl
conda activate det-rtdetr
python collect_results.py
echo FINALIZE DONE
