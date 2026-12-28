"""E0.3 joint distillation with class-frequency and box-size weighted detection losses, paired with joint_sweep."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import time

from run_kd import HERE, OUT, SOURCE, log, run

DEST = OUT / "reweight"
SWEEP = OUT / "joint_sweep"
WEIGHT = "0.3"
VARIANTS = ("cls", "size", "both")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = p.parse_args()
    DEST.mkdir(exist_ok=True)
    lock = (DEST / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (DEST / "queue.pid").write_text(str(os.getpid()))
    cfg = json.loads((OUT / "inputs.json").read_text())
    for path, digest in cfg["hashes"].items():
        with (SOURCE / path).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
    cfg.update(modes=["joint"], high_weight=WEIGHT, reweight=list(VARIANTS), cls_beta=1.0, size_gamma=0.5)
    cfg.pop("seeds")
    manifest = DEST / "inputs.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        assert {k: v for k, v in old.items() if k != "seeds"} == cfg, "Inputs changed. Keep experiments separate."
    cfg["seeds"] = sorted(set(args.seeds) | set(json.loads(manifest.read_text())["seeds"] if manifest.exists() else []))
    manifest.write_text(json.dumps(cfg, indent=2))
    for seed in args.seeds:
        for variant in args.variants:
            name = f"kd_joint_w{WEIGHT}_{variant}_s{seed}"
            folder = DEST / name
            folder.mkdir(exist_ok=True)
            if not (folder / "trained.json").exists():
                cmd = [HERE / "train_kd.py", "--mode", "joint", "--seed", str(seed), "--high-weight", WEIGHT,
                       "--reweight", variant, "--output", DEST, "--batch", str(cfg["batch"]),
                       "--epochs", str(cfg["epochs"])]
                if (folder / "weights/last.pt").exists():
                    cmd.append("--resume")
                log(f"START {name} {'resume' if '--resume' in cmd else 'fresh'}")
                start = time.monotonic()
                run(cmd, folder / "train.log")
                log(f"TRAINED {name} {(time.monotonic() - start) / 60:.2f} min")
            meta = json.loads((folder / "trained.json").read_text())
            assert meta["high_weight"] == float(WEIGHT) and meta["reweight"] == variant, meta
            # Same student, projector and first augmented batch as the unweighted E0.3 run of this seed.
            assert (folder / "initial.json").read_bytes() == (SWEEP / f"kd_joint_w{WEIGHT}_s{seed}/initial.json").read_bytes()
            with (folder / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["epoch"]) for r in rows] == list(range(1, cfg["epochs"] + 1))
            for r in rows:
                kd = sum(k * (float(r[f"train/p{i}_low"]) + float(WEIGHT) * float(r[f"train/p{i}_high"]))
                         for i, k in [(3, 2), (4, 1)]) / 30
                assert abs(kd - float(r["train/dis_loss"])) < 0.00003, r
            if not (folder / "metrics.json").exists():
                log(f"EVALUATE {name}")
                run([HERE / "eval_kd.py", name, "--output", DEST], folder / "eval.log")
            log(f"COMPLETE {name}")
            run([HERE / "compare_reweight.py"], DEST / "summary.log")
    log(f"ALL {len(args.seeds) * len(args.variants)} COMPLETE")


if __name__ == "__main__":
    main()
