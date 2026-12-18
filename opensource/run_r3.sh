#!/usr/bin/env bash
# Round 3: 2026-12-15 dataset (train/val only). Train in order D-FINE-S -> RT-DETRv2-S -> YOLOv8s -> YOLO26s,
# best checkpoint selected on val, then final COCO eval on val.
# Logs: code/logs/r3_<model>.log ; progress markers in code/logs/queue_r3.log
CODE=/home/cw0032/thesis/code
source /home/cw0032/miniconda3/etc/profile.d/conda.sh
mark() { echo "$(date '+%F %T') $*" >> $CODE/logs/queue_r3.log; }
run() {  # name env dir cmd...
  local name=$1 env=$2 dir=$3; shift 3
  mark "START $name"; conda activate $env; cd $dir
  "$@" > $CODE/logs/r3_$name.log 2>&1
  local rc=$?; mark "END $name rc=$rc"; return $rc
}

F=$CODE/D-FINE
run dfine_s det-dfine $F python train.py -c configs/dfine/custom/dfine_hgnetv2_s_blade_r3.yml \
    -t $CODE/weights/dfine_s_coco.pth --use-amp --seed 0 && {
  B=$F/output/blade_r3/dfine_hgnetv2_s/best_stg2.pth; [ -f $B ] || B=$F/output/blade_r3/dfine_hgnetv2_s/best_stg1.pth
  run dfine_s_val det-dfine $F python train.py -c configs/dfine/custom/dfine_hgnetv2_s_blade_r3.yml -r $B --test-only; }

R=$CODE/RT-DETR/rtdetrv2_pytorch
run rtdetrv2_r18 det-rtdetr $R python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_blade_r3.yml \
    -t $CODE/weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --use-amp --seed 0 \
  && run rtdetrv2_r18_val det-rtdetr $R python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_blade_r3.yml \
    -r output/blade_r3/rtdetrv2_r18vd/best.pth --test-only

run yolov8s det-yolo $CODE/ultralytics python blade/train_r3.py --model yolov8s.pt
run yolo26s det-yolo $CODE/ultralytics python blade/train_r3.py --model yolo26s.pt

mark "ALL DONE"
