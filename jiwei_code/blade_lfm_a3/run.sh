#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../ultralytics"
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/miniconda3/envs/det-yolo/bin:$PATH"
name=yolo26s-hsfpn-lfm-a3
test ! -e "runs/blade_r3/$name"
test ! -e "runs/blade_r3/${name}_val"
exec > "$HERE/train.log" 2>&1
trap 'echo "ERROR line $LINENO"; date -Is' ERR
date -Is
python -u "$HERE/train.py"
date -Is
python -u blade/coco_eval.py "$name" --weights best --out "$HERE/coco_best.json"
python -u blade/coco_eval.py "$name" --weights last --out "$HERE/coco_last.json"
date -Is
