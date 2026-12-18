"""Break down misses and false positives at each model's max-F1 threshold (val+test)."""
import json, numpy as np
exec(open(__file__.replace("err_breakdown.py", "loc_analysis.py")).read().split("thrs = [")[0])
M = json.load(open(OUT / "matches.json"))
gt = load("valtest"); anns = gt["g"]["annotations"]; A = {a["id"]: a for a in anns}
fps = {}
for m, name in MODELS.items():
    t = M[m]["thr"]["valtest"]
    d = [x for x in json.loads((CODE / f"analysis/preds/{m}_valtest.json").read_text()) if x["score"] >= t]
    miss = [r for r in M[m]["valtest"] if r["iou"] < .1]; conf = 0
    for r in miss:
        a = A[r["id"]]; o = [x for x in d if x["image_id"] == a["image_id"]]
        if o and iou_mat(a["bbox"], [x["bbox"] for x in o]).max() >= .5: conf += 1
    c = dict(match=0, wrong_cls=0, partial=0, background=0); fps[m] = []
    for x in d:
        g = [a for a in anns if a["image_id"] == x["image_id"]]
        io = iou_mat(x["bbox"], [a["bbox"] for a in g])[0] if g else np.zeros(0)
        same = np.array([a["category_id"] == x["category_id"] for a in g], bool)
        k = "match" if (io[same] >= .5).any() else "wrong_cls" if (io[~same] >= .5).any() else "partial" if (io >= .1).any() else "background"
        c[k] += 1
        if k == "background": fps[m].append(x)
    print(f"{name:12s} thr {t:.2f} | misses {len(miss)} (of which a wrong-class box is there: {conf}) | kept dets {len(d)}: {c}")
json.dump(fps, open(OUT / "fp_background.json", "w"))
