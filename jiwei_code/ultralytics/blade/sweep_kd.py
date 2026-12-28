"""Paired high-frequency weight sweep, isolated from the original runs."""
import csv
import fcntl
import hashlib
import json
import os
from run_kd import HERE, OUT, SOURCE, log, run

DEST = OUT / "joint_sweep"
WEIGHTS = ("0.1", "0.2", "0.3")


def main():
    DEST.mkdir(exist_ok=True)
    lock = (DEST / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (DEST / "queue.pid").write_text(str(os.getpid()))
    cfg = json.loads((OUT / "inputs.json").read_text())
    for path, digest in cfg["hashes"].items():
        with (SOURCE / path).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
    cfg.update(modes=["joint"], high_weights=WEIGHTS)
    (DEST / "inputs.json").write_text(json.dumps(cfg, indent=2))
    for seed in cfg["seeds"]:
        for weight in WEIGHTS:
            name = f"kd_joint_w{weight}_s{seed}"
            folder = DEST / name
            folder.mkdir(exist_ok=True)
            if not (folder / "trained.json").exists():
                cmd = [HERE / "train_kd.py", "--mode", "joint", "--seed", str(seed), "--high-weight", weight,
                       "--output", DEST, "--batch", str(cfg["batch"]), "--epochs", str(cfg["epochs"])]
                if (folder / "weights/last.pt").exists():
                    cmd.append("--resume")
                log(f"START {name} {cmd[-1]}")
                run(cmd, folder / "train.log")
            assert json.loads((folder / "trained.json").read_text())["high_weight"] == float(weight)
            assert (folder / "initial.json").read_bytes() == (OUT / f"kd_joint_s{seed}/initial.json").read_bytes()
            with (folder / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["epoch"]) for r in rows] == list(range(1, cfg["epochs"] + 1))
            for r in rows:
                kd = sum(k * (float(r[f"train/p{i}_low"]) + float(weight) * float(r[f"train/p{i}_high"]))
                         for i, k in [(3, 2), (4, 1)]) / 30
                assert abs(kd - float(r["train/dis_loss"])) < 0.00003, r
            if not (folder / "metrics.json").exists():
                log(f"EVALUATE {name}")
                run([HERE / "eval_kd.py", name, "--output", DEST], folder / "eval.log")
            log(f"COMPLETE {name}")
            run([HERE / "compare_kd.py"], DEST / "summary.log")
    log("ALL 9 COMPLETE")


if __name__ == "__main__":
    main()
