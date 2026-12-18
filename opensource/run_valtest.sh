#!/usr/bin/env bash
# Round 2: retrain the 4 baselines on the train split, evaluating EVERY epoch on merged val+test
# (code/data/blade_valtest). Per-epoch COCOeval arrays -> <run>/eval/<epoch>.pth; curves: plot_valtest.py
# Logs: code/logs/vt_<model>.log ; progress markers in code/logs/queue_vt.log
CODE=/home/cw0032/thesis/code
source /home/cw0032/miniconda3/etc/profile.d/conda.sh
export EVAL_SAVE_EVERY=1   # DETR solvers: save eval arrays every epoch
mark() { echo "$(date '+%F %T') $*" >> $CODE/logs/queue_vt.log; }
run() {  # name env dir cmd...
  local name=$1 env=$2 dir=$3; shift 3
  mark "START $name"; conda activate $env; cd $dir
  "$@" > $CODE/logs/vt_$name.log 2>&1
  mark "END $name rc=$?"
}

run yolov8s det-yolo $CODE/ultralytics python blade/train_valtest.py --model yolov8s.pt
run yolo26s det-yolo $CODE/ultralytics python blade/train_valtest.py --model yolo26s.pt
run rtdetrv2_r18 det-rtdetr $CODE/RT-DETR/rtdetrv2_pytorch python tools/train.py \
    -c configs/rtdetrv2/rtdetrv2_r18vd_blade_vt.yml -t $CODE/weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --use-amp --seed 0
run dfine_s det-dfine $CODE/D-FINE python train.py \
    -c configs/dfine/custom/dfine_hgnetv2_s_blade_vt.yml -t $CODE/weights/dfine_s_coco.pth --use-amp --seed 0

conda activate det-dfine; cd $CODE; python plot_valtest.py > logs/plot_valtest.log 2>&1
mark "ALL DONE"
