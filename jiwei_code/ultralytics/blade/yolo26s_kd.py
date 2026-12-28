"""Original YOLO26s student: no distillation (Y26-A) and E0.3 joint distillation (Y26-E0.3), same pipeline as
the HS-FPN-LFM experiments, to compare what the same teacher gives the original and the self-designed student."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import time

from run_kd import HERE, OUT, SOURCE, log, run

DEST = OUT / "yolo26s_kd"
WEIGHT = "0.3"
RUNS = (("base", f"kd_base_s{{}}", []), ("joint", f"kd_joint_w{WEIGHT}_s{{}}", ["--high-weight", WEIGHT]))


def wait_for_gpu():
    """Training needs ~9 GiB of the 12 GiB card: never share it with another compute process."""
    said = False
    while True:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.split()
        if not out:
            return
        if not said:
            log(f"WAIT GPU busy: pids {' '.join(out)}")
            said = True
        time.sleep(60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    DEST.mkdir(exist_ok=True)
    lock = (DEST / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (DEST / "queue.pid").write_text(str(os.getpid()))
    cfg = json.loads((OUT / "inputs.json").read_text())
    for path, digest in cfg["hashes"].items():
        with (SOURCE / path).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
    cfg.update(student="yolo26s", modes=["base", "joint"], high_weight=WEIGHT)
    cfg.pop("seeds")
    manifest = DEST / "inputs.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        assert {k: v for k, v in old.items() if k != "seeds"} == cfg, "Inputs changed. Keep experiments separate."
    cfg["seeds"] = sorted(set(args.seeds) | set(json.loads(manifest.read_text())["seeds"] if manifest.exists() else []))
    manifest.write_text(json.dumps(cfg, indent=2))
    for seed in args.seeds:
        for mode, pattern, extra in RUNS:
            name = pattern.format(seed)
            folder = DEST / name
            folder.mkdir(exist_ok=True)
            if not (folder / "trained.json").exists():
                cmd = [HERE / "train_kd.py", "--student", "yolo26s", "--mode", mode, "--seed", str(seed), *extra,
                       "--output", DEST, "--batch", str(cfg["batch"]), "--epochs", str(cfg["epochs"])]
                if (folder / "weights/last.pt").exists():
                    cmd.append("--resume")
                wait_for_gpu()
                log(f"START {name} {'resume' if '--resume' in cmd else 'fresh'}")
                start = time.monotonic()
                run(cmd, folder / "train.log")
                log(f"TRAINED {name} {(time.monotonic() - start) / 60:.2f} min")
            meta = json.loads((folder / "trained.json").read_text())
            assert meta["student"] == "yolo26s" and meta["mode"] == mode and meta["reweight"] == "none", meta
            # Same first augmented batch as the HS-FPN-LFM run of this seed; same projector init as its E0.3 run.
            mine = json.loads((folder / "initial.json").read_text())
            ref = json.loads((OUT / ("kd_base_s{}" if mode == "base" else f"joint_sweep/{pattern}").format(seed)
                              / "initial.json").read_text())
            if mine["batch"] != ref["batch"]:
                log(f"NOTE {name}: first batch differs from the HS-FPN-LFM run")
            if mode == "joint":
                assert mine["projector"] == ref["projector"], name
            with (folder / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["epoch"]) for r in rows] == list(range(1, cfg["epochs"] + 1))
            if mode == "joint":
                for r in rows:
                    kd = sum(k * (float(r[f"train/p{i}_low"]) + float(WEIGHT) * float(r[f"train/p{i}_high"]))
                             for i, k in [(3, 2), (4, 1)]) / 30
                    assert abs(kd - float(r["train/dis_loss"])) < 0.00003, r
            if not (folder / "metrics.json").exists():
                wait_for_gpu()
                log(f"EVALUATE {name}")
                run([HERE / "eval_kd.py", name, "--output", DEST], folder / "eval.log")
            log(f"COMPLETE {name}")
    log(f"ALL {len(args.seeds) * len(RUNS)} COMPLETE")


if __name__ == "__main__":
    main()
