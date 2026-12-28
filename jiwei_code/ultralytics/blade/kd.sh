#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true YOLO_CONFIG_DIR="$PWD/.venv-kd/ultra"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PATH="$PWD/.venv-kd/bin:$PATH"
unset PYTHONPATH
exec "$PWD/.venv-kd/bin/python" -u "jiwei_code/ultralytics/blade/${1:-run_kd.py}" "${@:2}"
