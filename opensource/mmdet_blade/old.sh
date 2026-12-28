#!/bin/bash
cd "$(dirname "$0")"
for k in yolo26s yolov8s rtdetr dfine;do
 env=$k; [[ $k == yolo* ]] && env=yolo
 [[ -f runs/$k/benchmark.json ]] && continue
 OMP_NUM_THREADS=2 "$HOME/miniconda3/envs/det-$env/bin/python" -u infer.py "$k" >logs/"$k".log 2>&1 || tail -n 10 logs/"$k".log
done
