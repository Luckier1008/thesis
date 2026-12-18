"""Train one quota group or evaluate the finished runs with the original COCO protocol."""
import argparse
import json

from ultralytics import YOLO
from blade import coco_eval
from quota import AUG, DATA, EPOCHS, GROUPS, N, Q, REPO, RUNS, SIZE, QuotaTrainer


def train(name):
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=False)
    mode, target = GROUPS[name]
    config = dict(group=name, mode=mode, target=target, images=N, positive=Q, negative_crops=0,
                  full=N-Q, full_last=0, max_up=2, max_window_ratio=0.95, margin=0.05,
                  placement_tries=10, seed_pattern="blade-v2:{group}:{zero_based_epoch}", **AUG)
    (folder / "crop_args.json").write_text(json.dumps(config, indent=2))
    model = YOLO(str(REPO / "yolo26s.pt"))
    model.train(trainer=QuotaTrainer, data=str(DATA / "data.yaml"), epochs=EPOCHS, imgsz=SIZE,
                batch=8, workers=8, seed=0, deterministic=False, patience=0, plots=True,
                project=str(RUNS), name=name, exist_ok=True, device=0, **AUG)
    records = [json.loads(line) for line in (folder / "crop_audit.jsonl").read_text().splitlines()]
    if [r["epoch"] for r in records] != list(range(1, EPOCHS + 1)) or any(len(r["crops"]) != Q for r in records):
        raise RuntimeError("Incomplete quota history")
    best = YOLO(str(folder / "weights/best.pt"))
    r = best.val(data=str(DATA / "data.yaml"), split="val", imgsz=SIZE, batch=1,
                 project=str(RUNS), name=f"{name}_val", exist_ok=True, plots=True)
    metrics = dict(model=name, mAP50=float(r.box.map50), mAP50_95=float(r.box.map), speed_ms=r.speed,
                   per_class_AP50={best.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
                   per_class_AP50_95={best.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap)})
    (RUNS / f"{name}_val/val_metrics.json").write_text(json.dumps(metrics, indent=2))


def evaluate(weights):
    coco_eval.RUNS = RUNS
    rows = {}
    for name in GROUPS:
        rows[name] = coco_eval.evaluate(name, imgsz=SIZE, weights=weights)
        (RUNS / f"coco_eval_{weights}.json").write_text(json.dumps(rows, indent=2))
        print(name, weights, rows[name], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[*GROUPS, "best", "last"])
    stage = parser.parse_args().stage
    train(stage) if stage in GROUPS else evaluate(stage)
