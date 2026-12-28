#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${BLADE_KD_ROOT:-/home/cw0032/thesis-kd}"
export PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true YOLO_CONFIG_DIR="$PWD/.venv-kd/ultra"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PATH="$PWD/.venv-kd/bin:$PATH" PYTHONPATH="$PWD/jiwei_code/ultralytics/blade:$PWD/jiwei_code/ultralytics"
OUT="$PWD/runs/ablation_1224"
mkdir -p "$OUT"
