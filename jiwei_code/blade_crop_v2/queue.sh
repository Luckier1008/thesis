#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/miniconda3/envs/det-yolo/bin:$PATH"
export PYTHONPATH="$(realpath ../ultralytics)"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p logs runs
exec >>logs/queue.log 2>&1
trap 'echo "$(date -Is) FAILED stage=$stage line=$LINENO"' ERR
for stage in a1 a2 a3 a4 a5 best last; do
    if [[ -f runs/${stage}_val/val_metrics.json ]]; then
        echo "$(date -Is) verified previously completed $stage"
        continue
    fi
    echo "$(date -Is) start $stage"
    python -u run.py "$stage" >>"logs/$stage.log" 2>&1
    echo "$(date -Is) done $stage"
done
