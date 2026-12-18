"""Count val+test localisation errors: right class, 0.1 <= IoU < 0.5, at each model's max-F1 score threshold."""
import json, numpy as np
exec(open(__file__.replace("count_loc_err.py", "loc_analysis.py")).read().split("thrs = [")[0])
M = json.load(open(OUT / "matches.json")); gt = load("valtest"); anns = gt["g"]["annotations"]
for m, name in MODELS.items():
    t = M[m]["thr"]["valtest"]
    gl = [r["id"] for r in M[m]["valtest"] if .1 <= r["iou"] < .5]          # GT side
    d = [x for x in json.loads((CODE / f"analysis/preds/{m}_valtest.json").read_text()) if x["score"] >= t]
    pl = 0                                                                    # prediction side
    for x in d:
        g = [a for a in anns if a["image_id"] == x["image_id"] and a["category_id"] == x["category_id"]]
        if g:
            io = iou_mat(x["bbox"], [a["bbox"] for a in g])[0]
            if io.max() < .5 and io.max() >= .1: pl += 1
    cls = [CLS[next(a["category_id"] for a in anns if a["id"] == i)] for i in gl]
    print(f"{name:12s} thr {t:.2f} | GT {len(gl):2d}/113 ({len(gl)/113:.1%}) ids {gl} classes {dict((c, cls.count(c)) for c in CLS)} | same-class preds at 0.1-0.5: {pl}/{len(d)}")
