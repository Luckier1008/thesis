#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 9>"$OUT/train.lock"
flock -n 9 || exit 1
for g in size equal; do
  if [[ $g == size ]]; then name=kd_base_size_s0; else name=kd_joint_w3.0_s0; fi
  if [[ ! -f "$OUT/$name/trained.json" ]]; then
    opts=()
    if [[ -f "$OUT/$name/weights/last.pt" ]]; then opts=(--resume); fi
    date; echo "training $g"
    python -u "$HERE/train_extra.py" "$g" "${opts[@]}" >>"$OUT/$g.log" 2>&1 || { tail -c 1600 "$OUT/$g.log"; exit 1; }
  fi
  if [[ ! -f "$OUT/$name/metrics.json" ]]; then
    python -u jiwei_code/ultralytics/blade/eval_kd.py "$name" --output "$OUT" >>"$OUT/$g.eval.log" 2>&1 || { tail -c 1600 "$OUT/$g.eval.log"; exit 1; }
  fi
  date; echo "complete $g"
done
