"""Run all five paired modes on one GPU; relaunch the same command to continue the queue."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs"
SOURCE = Path(os.environ.get("BLADE_SOURCE", "/home/cw0032/thesis"))
MODES = ("base", "spatial", "joint", "low", "high")


def log(msg):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), msg, flush=True)


def run(cmd, logfile):
    with logfile.open("a") as f:
        print(datetime.now().isoformat(), *cmd, file=f, flush=True)
        subprocess.run([sys.executable, "-u", *cmd], stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, choices=(4, 8), default=8)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (OUT / "queue.pid").write_text(str(os.getpid()))
    hashes = {}
    for rel in (
        "jiwei_code/ultralytics/yolo26s.pt",
        "opensource/RT-DETR/rtdetrv2_pytorch/output/blade_r3/rtdetrv2_r18vd/best.pth",
        "datasets/blade_defect_det/annotations/instances_train.json",
        "datasets/blade_defect_det/annotations/instances_val.json",
    ):
        with (SOURCE / rel).open("rb") as f:
            hashes[rel] = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = OUT / "inputs.json"
    config = dict(batch=args.batch, hashes=hashes, seeds=[0, 1, 2], modes=list(MODES), epochs=200)
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Queue inputs changed. Keep experiments separate.")
    manifest.write_text(json.dumps(config, indent=2))
    for seed in range(3):
        for mode in MODES:
            name = f"kd_{mode}_s{seed}"
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            if not (folder / "trained.json").exists():
                cmd = [HERE / "train_kd.py", "--mode", mode, "--seed", str(seed), "--batch", str(args.batch)]
                if (folder / "weights/last.pt").exists():
                    cmd.append("--resume")
                log(f"START {name} {'resume' if '--resume' in cmd else 'fresh'}")
                start = time.monotonic()
                run(cmd, folder / "train.log")
                elapsed = (time.monotonic() - start) / 60
                log(f"TRAINED {name} {elapsed:.2f} min")
            with (folder / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(row["epoch"]) for row in rows] == list(range(1, 201)), name
            if not (folder / "metrics.json").exists():
                log(f"EVALUATE {name}")
                run([HERE / "eval_kd.py", name], folder / "eval.log")
            log(f"COMPLETE {name}")
    run([HERE / "eval_kd.py", "--summary"], OUT / "summary.log")
    log("ALL 15 COMPLETE")


if __name__ == "__main__":
    main()
