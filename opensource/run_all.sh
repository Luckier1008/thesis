#!/usr/bin/env bash
# Sequentially train + test-evaluate the 4 baselines on blade_defect_det (single GPU).
# Logs: code/logs/train_<model>.log ; progress markers in code/logs/queue.log
CODE=/home/cw0032/thesis/code
source /home/cw0032/miniconda3/etc/profile.d/conda.sh
mark() { echo "$(date '+%F %T') $*" >> $CODE/logs/queue.log; }

run() {  # name env dir cmd...
  local name=$1 env=$2 dir=$3; shift 3
  mark "START $name"
  conda activate $env; cd $dir
  "$@" > $CODE/logs/train_$name.log 2>&1
  local rc=$?; mark "END $name rc=$rc"; return $rc
}

run yolov8s det-yolo $CODE/ultralytics python blade/train.py --model yolov8s.pt
run yolo26s det-yolo $CODE/ultralytics python blade/train.py --model yolo26s.pt

R=$CODE/RT-DETR/rtdetrv2_pytorch
run rtdetrv2_r18 det-rtdetr $R python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_blade.yml \
    -t $CODE/weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --use-amp --seed 0 \
  && run rtdetrv2_r18_test det-rtdetr $R python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_blade_test.yml \
    -r output/blade/rtdetrv2_r18vd/best.pth --test-only

F=$CODE/D-FINE
run dfine_s det-dfine $F python train.py -c configs/dfine/custom/dfine_hgnetv2_s_blade.yml \
    -t $CODE/weights/dfine_s_coco.pth --use-amp --seed 0
B=$F/output/blade/dfine_hgnetv2_s/best_stg2.pth; [ -f $B ] || B=$F/output/blade/dfine_hgnetv2_s/best_stg1.pth
run dfine_s_test det-dfine $F python train.py -c configs/dfine/custom/dfine_hgnetv2_s_blade_test.yml -r $B --test-only

mark "ALL DONE"
