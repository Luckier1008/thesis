#!/usr/bin/env bash
# Borrow matching local binary packages without editing either source environment.
set -euo pipefail
cd "$(dirname "$0")/../../.."
envs="${CONDA_ENVS_PATH:-$HOME/miniconda3/envs}"
test -x "$envs/det-yolo/bin/python"
test -d "$envs/det-rtdetr/lib/python3.11/site-packages"
if [[ ! -x .venv-kd/bin/python ]]; then
    "$envs/det-yolo/bin/python" -m venv --without-pip .venv-kd
fi
printf '%s\n' "$PWD/jiwei_code/ultralytics" "$PWD/opensource/RT-DETR/rtdetrv2_pytorch" \
    "$envs/det-yolo/lib/python3.11/site-packages" "$envs/det-rtdetr/lib/python3.11/site-packages" \
    >.venv-kd/lib/python3.11/site-packages/blade.pth
