#!/usr/bin/env bash
# A0-A5 scale-aware crop ablation on YOLO26s, run one after another (logs in runs/blade_r3/logs/).
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate det-yolo
export PYTHONPATH=$PWD
mkdir -p runs/blade_r3/logs
run() { name=$1; shift; [ -f "runs/blade_r3/${name}_val/val_metrics.json" ] && { echo "skip $name (done)"; return; }; echo "$(date '+%F %T') start $name"; python blade/train_crop.py --name "$name" "$@" > "runs/blade_r3/logs/$name.log" 2>&1; echo "$(date '+%F %T') done $name"; }
run crop_a0 --crop none
run crop_a1 --crop fixed
run crop_a2 --crop random
run crop_a3 --crop scale
run crop_a4 --crop scale --neg 0.1
run crop_a5 --crop scale --neg 0.1 --full-last 20
