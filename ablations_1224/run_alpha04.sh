#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 9>"$OUT/train.lock"
flock 9
name=kd_joint_w0.4_s0
date
if [[ ! -f "$OUT/$name/trained.json" ]]; then
    opts=()
    if [[ -f "$OUT/$name/weights/last.pt" ]]; then opts=(--resume); fi
    python -u "$HERE/alpha04.py" "${opts[@]}" >>"$OUT/alpha04.log" 2>&1 || { tail -c 1600 "$OUT/alpha04.log"; exit 1; }
fi
if [[ ! -f "$OUT/$name/metrics.json" ]]; then
    python -u jiwei_code/ultralytics/blade/eval_kd.py "$name" --output "$OUT" >>"$OUT/alpha04.eval.log" 2>&1 || { tail -c 1600 "$OUT/alpha04.eval.log"; exit 1; }
fi
echo "complete E4"; date
