#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 8>"$OUT/deploy.lock"
flock -n 8 || exit 1
[[ -f "$OUT/deploy/matched.onnx" ]] || CUDA_VISIBLE_DEVICES="" python -u "$HERE/export_model.py" >> "$OUT/export.log" 2>&1
[[ -f "$OUT/deploy/coverage.json" ]] || CUDA_VISIBLE_DEVICES="" python -u "$HERE/calibrate.py" >> "$OUT/calib.log" 2>&1
exec 9>"$OUT/train.lock"
flock 9
date
for name in TRT Q0 QD QS QO; do
    python -u "$HERE/deploy.py" build "$name" >> "$OUT/build.$name.log" 2>&1 || { tail -c 1600 "$OUT/build.$name.log"; exit 1; }
    echo "$name built"
done
date
python -u "$HERE/deploy.py" score >> "$OUT/score.log" 2>&1 || { tail -c 1600 "$OUT/score.log"; exit 1; }
date
