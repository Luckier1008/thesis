"""Multi-defect expansion of blade_defect_det (`mixgen_*`): images that contain 2 or 3 defect classes.

Every synthetic image starts from a host image of the split (any image of the split: real, procedural `synth`,
`cdgen_*`, `crackgen_*`) and keeps its defects and boxes. Defects of the missing classes are taken from other
images of the same split (donors), reshaped and blended onto the host blade with the SDXL-inpainting pipeline of
build_cd_aigen.py (ratio composite -> SDXL re-draws the boundary band -> noise matched -> box re-measured from the
colour difference). One donor per added class, so an image is a combination of two or three dataset images.
Placement follows the rules validated for the single-class expansions:
  leading_edge_erosion  along the span on the leading-edge line (build_lee_aigen.lee_place)
  crack                 thin dark lines, mostly transverse, length 0.12-0.8 x local blade width (build_crack_aigen)
  coating_detachment    blobs anywhere on the blade (build_cd_aigen.place)
New defects never overlap the host's defects, whose pixels are left untouched. The new defect's sharpness is
matched to that of the host's own defects. Hosts, donors and templates never cross splits.

Quantities: train gets new images until their boxes (host + added) reach 1/5 of the current train boxes;
val and test get one new image per image of the split (doubling the image count).

  python build_mixgen.py prepare                  # host blade masks, defect template bank, review sheets
  python build_mixgen.py plan                     # host / added classes / counts per new image -> plan.json
  python build_mixgen.py generate [--limit N] [--only NAME ...] [--reseed K]   (needs GPU)
  python build_mixgen.py check                    # formats, counts, vis/, labelme_view/, README.md
Run with /home/cw0032/thesis/.venv-inpaint/bin/python.  Output: datasets/blade_defect_det_mixgen
"""
import argparse, csv, json, math, sys, time, zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import build_cd_aigen as cd  # noqa: E402  (must be imported before the crack / lee modules patch its globals)

CD_CFG = dict(prompt=cd.PROMPT, neg=cd.NEG, width=cd.WIDTH_RANGE)
import build_crack_aigen as ck  # noqa: E402
import build_lee_aigen as le  # noqa: E402
from build_aug_dataset import extract_blob, pca, crop_mask  # noqa: E402
from synth_crack import imread  # noqa: E402
from synth_generate import blade_mask  # noqa: E402

ROOT = cd.ROOT
SRC = ROOT / "blade_defect_det"
OUT = ROOT / "blade_defect_det_mixgen"
PREP = OUT / "prep"
SPLITS = ["train", "val", "test"]
CLASSES = cd.CLASSES
LM = ["Leading Edge Erosion", "Coating Detachment", "crack"]
COL = [(0, 140, 255), (255, 80, 0), (0, 0, 255)]  # BGR per class
PREFIX = "mixgen"
SEED = 2031
TRAIN_FRAC = 0.2  # train: boxes in new images = 1/5 of the current train boxes
CFG = {
    0: dict(prompt=le.PROMPT, neg=le.NEG, thin=False, width=(0.45, 1.0)),
    1: dict(prompt=CD_CFG["prompt"], neg=CD_CFG["neg"], thin=False, width=CD_CFG["width"]),
    2: dict(prompt=ck.PROMPT, neg=ck.NEG, thin=True, width=(0.6, 1.1)),
}
MIN_VIS = 12.0  # Lab dE (8-bit scale), 75th percentile inside the new defect
SIG_MAX = {0: 1.1, 1: 0.8, 2: 0.5}  # sharpness matching may blur a defect at most this much (cracks stay crisp)
N_DIST = {0: ([1, 2], [0.6, 0.4]), 1: ([1, 2], [0.7, 0.3]), 2: ([1, 2, 3], [0.5, 0.35, 0.15])}
COMBOS = [(0, 1), (0, 2), (1, 2), (0, 1, 2)]
TARGET = {(0, 1): 2 / 9, (0, 2): 2 / 9, (1, 2): 2 / 9, (0, 1, 2): 1 / 3}


def use_class(c):
    cd.PROMPT, cd.NEG, cd.THIN, cd.WIDTH_RANGE = CFG[c]["prompt"], CFG[c]["neg"], CFG[c]["thin"], CFG[c]["width"]
    cd.BAND, cd.LOWFREQ = True, False


def load_split(sp):
    g = json.loads((SRC / "annotations" / f"instances_{sp}.json").read_text())
    by = defaultdict(list)
    for a in g["annotations"]:
        by[a["image_id"]].append(a)
    return [dict(file=i["file_name"], W=i["width"], H=i["height"],
                 objs=[(a["category_id"], np.array(a["segmentation"][0], np.float64).reshape(-1, 2), a["id"])
                       for a in by[i["id"]]]) for i in g["images"]]


# ------------------------------------------------------------------ 1. prepare: masks + template bank
def prepare():
    stats = Counter()
    for sp in SPLITS:
        (PREP / "masks" / sp).mkdir(parents=True, exist_ok=True)
        (PREP / "bank" / sp).mkdir(parents=True, exist_ok=True)
        hosts, bank, tiles_h, tiles_t = {}, {}, [], defaultdict(list)
        for im in load_split(sp):
            img = imread(SRC / "images" / sp / im["file"])
            stem = Path(im["file"]).stem
            m, s = blade_mask(img)
            cv2.imwrite(str(PREP / "masks" / sp / f"{stem}.png"), m)
            # host usable? blade large enough and the existing defects on (or right next to) the blade
            md = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
            inside = [md[min(int(p.mean(0)[1] * s), m.shape[0] - 1), min(int(p.mean(0)[0] * s), m.shape[1] - 1)] > 0
                      for _, p, _ in im["objs"]]
            frac = float((m > 0).mean())
            ok = frac > 0.04 and np.mean(inside) >= 0.5
            hosts[im["file"]] = dict(scale=s, mask_frac=round(frac, 3), boxes_on_blade=round(float(np.mean(inside)), 2),
                                     ok=bool(ok), classes=sorted({c for c, _, _ in im["objs"]}), n=len(im["objs"]))
            stats[f"{sp}_host_{'ok' if ok else 'bad'}"] += 1
            # review tile: image + mask overlay + boxes
            sm = cv2.resize(img, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
            ov = sm.copy(); ov[m > 0] = (0.6 * ov[m > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
            for c, p, _ in im["objs"]:
                cv2.polylines(ov, [np.round(p * s).astype(np.int32)], True, COL[c], 3)
            f = 300 / max(ov.shape[:2]); ov = cv2.resize(ov, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            cell = np.full((330, 310, 3), 255, np.uint8); cell[28:28 + ov.shape[0], 5:5 + ov.shape[1]] = ov
            cv2.putText(cell, f"{stem[:26]} {'OK' if ok else 'BAD'}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 120, 0) if ok else (0, 0, 220), 1)
            tiles_h.append(cell)
            # templates from every box
            for c, p, aid in im["objs"]:
                t = extract_blob(img, p)
                key = f"{aid:05d}"
                if t is None or t == "mixed":
                    bank[key] = dict(cls=c, file=im["file"], ok=False, why="mixed" if t else "fail")
                    stats[f"{sp}_{CLASSES[c]}_{'mixed' if t else 'fail'}"] += 1
                    continue
                alpha, ratio = t["alpha"], t["ratio"]
                core = alpha > 0.5
                if core.sum() < 5:
                    core = alpha > 0.5 * alpha.max()
                ctr, phi, Lt, Wt = pca(core)
                med = float(np.median(ratio[core].mean(1))) if core.any() else 1.0
                why = ""
                if c == 2 and med >= 0.96:
                    why = "light"
                elif c == 0 and med >= 0.9:
                    why = "light"
                elif c == 0 and Lt / Wt < 1.8:
                    why = "compact"
                rect = cv2.minAreaRect(p.astype(np.float32))
                mx = max(im["W"], im["H"])
                bank[key] = dict(cls=c, file=im["file"], ok=not why, why=why, med=round(med, 3),
                                 long_rel=float(max(rect[1]) / mx), short_rel=float(min(rect[1]) / mx), src_max=mx,
                                 Lt=round(float(Lt), 1))
                np.savez_compressed(PREP / "bank" / sp / f"{key}.npz", ratio=ratio.astype(np.float16),
                                    alpha=alpha.astype(np.float16))
                stats[f"{sp}_{CLASSES[c]}_{'ok' if not why else why}"] += 1
                crop, keep, _ = t["vis"]
                s2 = 150 / max(crop.shape[:2])
                tl = cv2.resize(crop, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
                ks = cv2.resize(keep, (tl.shape[1], tl.shape[0]), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(ks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                pair = np.hstack([tl, cv2.drawContours(tl.copy(), cnts, -1, (0, 255, 0), 1)])
                cell = np.full((180, 310, 3), 255, np.uint8)
                cell[24:24 + min(pair.shape[0], 156), :min(pair.shape[1], 310)] = pair[:156, :310]
                cv2.putText(cell, f"{key} {stem[:16]} {why or 'ok'}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (0, 0, 0) if not why else (0, 0, 220), 1)
                tiles_t[c].append(cell)
        json.dump(hosts, open(PREP / f"hosts_{sp}.json", "w"), indent=1)
        json.dump(bank, open(PREP / f"bank_{sp}.json", "w"), indent=1)
        sheets(tiles_h, 6, 5, PREP / "sheets" / f"hosts_{sp}")
        for c, tl in tiles_t.items():
            sheets(tl, 6, 6, PREP / "sheets" / f"tpl_{sp}_{CLASSES[c]}")
        print(sp, "done", flush=True)
    print(dict(sorted(stats.items())))


def sheets(tiles, cols, rows, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    if not tiles:
        return
    h, w = tiles[0].shape[:2]
    tiles = tiles + [np.full((h, w, 3), 255, np.uint8)] * (-len(tiles) % cols)
    rr = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    for k in range(0, len(rr), rows):
        cv2.imwrite(f"{stem}_{k // rows}.jpg", np.vstack(rr[k:k + rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def load_prep(sp):
    hosts = json.loads((PREP / f"hosts_{sp}.json").read_text())
    bank = json.loads((PREP / f"bank_{sp}.json").read_text())
    excl = PREP / "exclude.json"  # hand review: {"hosts": [...], "templates": [...]} (file names / keys)
    ex = json.loads(excl.read_text()) if excl.exists() else {}
    for f in ex.get("hosts", []):
        if f in hosts:
            hosts[f]["ok"] = False
    for k in ex.get("templates", {}).get(sp, []):
        if k in bank:
            bank[k]["ok"] = False
    return hosts, bank


# ------------------------------------------------------------------ 2. plan: host + classes to add
def axis_ok(sp, file, scale, rng, k=40):
    """Can erosion / cracks be placed (blade direction measurable at enough points of the mask)?"""
    m = cv2.imread(str(PREP / "masks" / sp / f"{Path(file).stem}.png"), cv2.IMREAD_GRAYSCALE)
    geo = geometry(m, scale)
    if geo is None:
        return False
    zy, zx = geo["crack_zone"]
    if len(zx) == 0:
        return False
    idx = rng.integers(len(zx), size=k)
    good = sum(le.local_axis(geo["m"], int(zx[i]), int(zy[i]), geo["r_ax"]) is not None for i in idx)
    return good >= 0.3 * k


def choose_add(H, counts, rng, axis=True):
    """Classes to add to a host with class set H so that the combo counts follow TARGET.
    Without a measurable blade axis only coating detachment can be added."""
    miss = [c for c in range(3) if c not in H and (axis or c == 1)]
    if not miss:
        return None
    opts = [tuple(sorted(set(H) | {c})) for c in miss]
    if len(miss) == 2:
        opts.append((0, 1, 2))
    tot = sum(counts.values()) + 1
    def gap(o):
        return counts[o] / tot - TARGET[o] + rng.uniform(0, 0.02)
    best = min(opts, key=gap)
    return [c for c in best if c not in H]


def plan():
    rng = np.random.default_rng(SEED)
    jobs = {}
    for sp in SPLITS:
        hosts, bank = load_prep(sp)
        donors = Counter(b["cls"] for b in bank.values() if b["ok"])
        ax = {f: axis_ok(sp, f, h["scale"], rng) for f, h in hosts.items() if h["ok"]}
        ok_hosts = [f for f, h in hosts.items() if h["ok"] and 0 < len(h["classes"]) < 3
                    and choose_add(h["classes"], Counter(), rng, ax[f]) is not None]
        print(sp, "hosts without blade axis:", sorted(f for f in ax if not ax[f]))
        order = [ok_hosts[i] for i in rng.permutation(len(ok_hosts))]
        counts = Counter()
        lst = []
        if sp == "train":
            n_box = sum(h["n"] for h in hosts.values())
            budget = round(TRAIN_FRAC * n_box)
            total = 0
            for f in order:
                h = hosts[f]
                if h["n"] > 3:
                    continue
                add = choose_add(h["classes"], counts, rng, ax[f])
                n = {c: int(rng.choice(N_DIST[c][0], p=N_DIST[c][1])) for c in add}
                if total + h["n"] + sum(n.values()) > budget + 2:
                    continue
                total += h["n"] + sum(n.values())
                counts[tuple(sorted(set(h["classes"]) | set(add)))] += 1
                lst.append(dict(host=f, add={str(c): k for c, k in n.items()}, use=0))
                if total >= budget:
                    break
            print(sp, "budget", budget, "planned boxes", total)
        else:
            need = len(hosts)  # double the image count
            k = 0
            while len(lst) < need:
                f = order[k % len(order)]
                h = hosts[f]
                add = choose_add(h["classes"], counts, rng, ax[f])
                n = {c: int(rng.choice(N_DIST[c][0], p=N_DIST[c][1])) for c in add}
                counts[tuple(sorted(set(h["classes"]) | set(add)))] += 1
                lst.append(dict(host=f, add={str(c): k2 for c, k2 in n.items()}, use=k // len(order)))
                k += 1
        for j in lst:
            stem = Path(j["host"]).stem
            j["name"] = f"{PREFIX}_{stem}" + (f"_{j['use']}" if j["use"] else "")
        jobs[sp] = lst
        print(sp, len(lst), "images", dict(counts), "donor templates", dict(donors),
              "hosts ok", len(ok_hosts), "/", len(hosts))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(jobs, open(OUT / "plan.json", "w"), indent=1)


def replace(sp, drop, dry=False, k=0):
    """Swap planned jobs (bad host mask / unplaceable) for unused hosts of the split, keeping the train box budget
    and the combo balance. dry: only write a mask sheet of the next candidate hosts for review."""
    jobs = json.loads((OUT / "plan.json").read_text())
    hosts, _ = load_prep(sp)
    keep = [j for j in jobs[sp] if j["name"] not in drop]
    gone = [j for j in jobs[sp] if j["name"] in drop]
    nb = lambda j: hosts[j["host"]]["n"] + sum(j["add"].values())
    need = sum(nb(j) for j in gone) if sp == "train" else len(gone)
    counts = Counter(tuple(sorted(set(hosts[j["host"]]["classes"]) | {int(c) for c in j["add"]})) for j in keep)
    rng = np.random.default_rng([SEED, 7, k])
    used = Counter(j["host"] for j in jobs[sp])
    crc = lambda f: zlib.crc32(f"{SEED}/{k}/{f}".encode())
    base = lambda h: h["ok"] and 0 < len(h["classes"]) < 3
    cand = sorted(f for f, h in hosts.items() if base(h) and f not in used and (sp != "train" or h["n"] <= 3))
    cand.sort(key=crc)  # stable order: excluding a host keeps the rest
    if sp != "train":  # val/test count images: when unused hosts run out, reuse the least-used ones (new crop/flip)
        bad = {j["host"] for j in gone}
        cand += sorted((f for f, h in hosts.items() if base(h) and f in used and f not in bad),
                       key=lambda f: (used[f], hosts[f]["scale"] > 0.5, crc(f)))  # big images first: crops differ
    if dry:
        tiles = []
        for f in cand[:18]:
            img = imread(SRC / "images" / sp / f)
            m = cv2.imread(str(PREP / "masks" / sp / f"{Path(f).stem}.png"), cv2.IMREAD_GRAYSCALE)
            sc = 300 / max(img.shape[:2]); t = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            mm = cv2.resize(m, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            t[mm] = (0.55 * t[mm] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            t = cv2.copyMakeBorder(t, 18, 300 - t.shape[0], 0, 300 - t.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
            cv2.putText(t, f, (2, 13), 0, 0.45, (0, 0, 0), 1); tiles.append(t)
        sheets(tiles, 6, 3, PREP / "sheets" / f"replace_{sp}")
        print("candidates:", cand[:18])
        return
    total, new = 0, []
    for f in cand:
        h = hosts[f]
        ax = axis_ok(sp, f, h["scale"], rng)
        add = choose_add(h["classes"], counts, rng, ax)
        if add is None:
            continue
        n = {c: int(rng.choice(N_DIST[c][0], p=N_DIST[c][1])) for c in add}
        b = h["n"] + sum(n.values()) if sp == "train" else 1
        if sp == "train" and total + b > need + 2:
            continue
        total += b
        counts[tuple(sorted(set(h["classes"]) | set(add)))] += 1
        taken = {j["name"] for j in jobs[sp]} | {j["name"] for j in new}  # dropped jobs' names stay taken
        u = next(i for i in range(99) if f"{PREFIX}_{Path(f).stem}" + (f"_{i}" if i else "") not in taken)
        used[f] += 1
        new.append(dict(host=f, add={str(c): v for c, v in n.items()}, use=u,
                        name=f"{PREFIX}_{Path(f).stem}" + (f"_{u}" if u else "")))
        if total >= need:
            break
    jobs[sp] = keep + new
    json.dump(jobs, open(OUT / "plan.json", "w"), indent=1)
    print(sp, "dropped", [j["name"] for j in gone], "need", need, "added", total, [(j["name"], j["add"]) for j in new])


def forget(sp, names):
    """Delete generated outputs of these names (they are re-made by the next `generate`)."""
    for d, ext in (("images", "jpg"), ("labels", "txt"), ("labels_obb", "txt"), ("labelme", "json"), ("review", "jpg")):
        for n in names:
            (OUT / d / sp / f"{n}.{ext}").unlink(missing_ok=True)
    cj = OUT / "annotations" / f"instances_{sp}.json"
    g = json.loads(cj.read_text())
    drop = {i["id"] for i in g["images"] if Path(i["file_name"]).stem in names}
    g["images"] = [i for i in g["images"] if i["id"] not in drop]
    g["annotations"] = [a for a in g["annotations"] if a["image_id"] not in drop]
    cj.write_text(json.dumps(g, ensure_ascii=False))
    mp = OUT / f"file_mapping_{sp}.csv"
    rows = [r for r in csv.DictReader(open(mp, encoding="utf-8")) if Path(r["file"]).stem not in names]
    with open(mp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) if rows else ["file"]); w.writeheader(); w.writerows(rows)
    print(sp, "forgot", len(drop), "images; left", len(g["images"]))


# ------------------------------------------------------------------ 3. placement
def geometry(msm, s):
    m = (msm > 0).astype(np.uint8)
    if m.sum() < 1500:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    hw = float(dt.max())
    k = 2 * int(hw) + 1
    ridge = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    dtn = dt / np.maximum(ridge, 1)
    return dict(m=m, s=s, dt=dt, hw=hw, ridge=ridge,
                er=cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))),
                inner=cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
                crack_zone=np.where((dtn > 0.15) & (m > 0)),
                lee_zone={"edge": np.where((dtn > 0.05) & (dtn < 0.35) & (m > 0)), "ridge": np.where((dtn > 0.6) & (m > 0))},
                r_ax=max(int(3 * hw), 30), blade_w=2 * hw / s)


def blur_metric(g, m):
    """Crete-Roffet no-reference blur (0 sharp .. 1 blurry) of gray image g inside bool mask m."""
    out = []
    for ax, k in ((0, (1, 9)), (1, (9, 1))):
        b = cv2.blur(g, k)
        d = np.abs(np.diff(g, axis=ax)); db = np.abs(np.diff(b, axis=ax))
        mm = (m[1:] & m[:-1]) if ax == 0 else (m[:, 1:] & m[:, :-1])
        sf = d[mm].sum()
        if sf < 1e-3:
            continue
        out.append((sf - np.maximum(0, d - db)[mm].sum()) / sf)
    return max(out) if out else None


def host_blur(img, polys):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    vals = []
    for p in polys:
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        pad = int(0.15 * max(x1 - x0, y1 - y0)) + 2
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad); X1, Y1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
        if X1 - X0 < 6 or Y1 - Y0 < 6:
            continue
        m = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        cv2.fillPoly(m, [np.round(p - [X0, Y0]).astype(np.int32)], 1)
        v = blur_metric(g[Y0:Y1, X0:X1], m > 0)
        if v is not None:
            vals.append(v)
    return float(np.median(vals)) if vals else None


def match_sharpness(img, ratio, alpha, cx, cy, ref, smax=1.5):
    """Blur the rendered defect until its blur metric on the host matches the host defects' (never sharpen)."""
    if ref is None:
        return ratio, alpha, 0.0
    h, w = alpha.shape
    x0, y0 = cx - w // 2, cy - h // 2
    crop = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
    foot = cv2.dilate((alpha > 0.1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    best = None
    for sig in [g for g in (0.0, 0.5, 0.8, 1.1, 1.5) if g <= smax]:
        r, a = (ratio, alpha) if sig == 0 else (cv2.GaussianBlur(ratio, (0, 0), sig), cv2.GaussianBlur(alpha, (0, 0), sig))
        comp = crop * (1 + a[..., None] * (r - 1))
        v = blur_metric(cv2.cvtColor(np.clip(comp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), foot)
        if v is None:
            return ratio, alpha, 0.0
        if best is None:
            best = (sig, r, a, v)
            if v >= ref - 0.03:
                break  # already as blurry as the host
        elif abs(v - ref) < abs(best[3] - ref):
            best = (sig, r, a, v)
    return best[1], best[2], best[0]


def candidate(cls, t, out, geo, occ, rng, prev, tries):
    """Sample position / length / angle for one defect following the class rules. Returns render or None."""
    H, W = out.shape[:2]
    m, s = geo["m"], geo["s"]
    info = {}
    if cls == 1:  # coating detachment: blob anywhere on the blade
        ys, xs = np.where(geo["er"] > 0)
        if len(xs) == 0:
            return None
        L = t["long_rel"] * max(H, W) * rng.uniform(0.6, 1.5) * 0.97 ** tries
        L = float(min(max(L, 14), 0.6 * geo["blade_w"]))
        if L / t["pca"][2] > 2.0:  # upscaled templates look soft / smeared
            return None
        ang = rng.uniform(0, 360)
        j = int(rng.integers(len(xs))); cx, cy = int(xs[j] / s), int(ys[j] / s)
        allow = geo["er"]
    else:
        near = prev is not None and rng.random() < (0.6 if cls == 0 else 0.5) and tries < 40
        if cls == 0:
            if near:
                px, py, pax, pL, mode = prev
                d = (pL * rng.uniform(0.9, 2.5)) * (1 if rng.random() < 0.5 else -1)
                lat = rng.normal(0, 0.15 * pL); th = math.radians(pax)
                cx = int(px + d * math.cos(th) - lat * math.sin(th)); cy = int(py + d * math.sin(th) + lat * math.cos(th))
            else:
                mode = "edge" if rng.random() < 0.45 else "ridge"
                zy, zx = geo["lee_zone"][mode]
                if len(zx) == 0:
                    return None
                j = int(rng.integers(len(zx))); cx, cy = int(zx[j] / s), int(zy[j] / s)
            info["mode"] = mode
        else:
            if near:
                px, py, _, pL, _ = prev
                a = rng.uniform(0, 2 * math.pi); d = pL * rng.uniform(0.6, 1.6)
                cx, cy = int(px + d * math.cos(a)), int(py + d * math.sin(a))
            else:
                zy, zx = geo["crack_zone"]
                if len(zx) == 0:
                    return None
                j = int(rng.integers(len(zx))); cx, cy = int(zx[j] / s), int(zy[j] / s)
        if not (0 <= cx < W and 0 <= cy < H):
            return None
        sx, sy = min(int(cx * s), m.shape[1] - 1), min(int(cy * s), m.shape[0] - 1)
        ax = le.local_axis(m, sx, sy, geo["r_ax"])
        if ax is None or not m[sy, sx]:
            return None
        bw = 2 * float(geo["ridge"][sy, sx]) / s
        if cls == 0:
            L = bw * math.exp(rng.uniform(math.log(0.1), math.log(0.8))) * 0.97 ** tries
            L = float(max(min(L, 2.0 * t["pca"][2]), 14))
            if L > 0.9 * bw:
                return None
            ang = ax + float(np.clip(rng.normal(0, 5), -12, 12)) + (180 if rng.random() < 0.5 else 0)
        else:
            L = bw * math.exp(rng.uniform(math.log(0.12), math.log(0.8))) * 0.97 ** tries
            L = float(max(min(L, 2.0 * t["pca"][2]), 14))
            u = rng.random()
            if u < 0.5:
                kind, rel = "transverse", 90 + rng.normal(0, 12)
            elif u < 0.8:
                kind, rel = "oblique", rng.uniform(20, 70) * (1 if rng.random() < 0.5 else -1)
            else:
                kind, rel = "longitudinal", rng.normal(0, 8)
            ang = ax + rel + (180 if rng.random() < 0.5 else 0)
            info["kind"] = kind
        info.update(near=bool(near), blade_axis=round(ax % 180, 1))
        allow = geo["inner"]
    ratio, alpha, prm = cd.render_cd(t, rng, L, ang)
    if cls != 1:
        ratio = np.minimum(ratio, 1.0)  # erosion and cracks only darken the surface
    h, w = alpha.shape
    fy, fx = np.where(alpha > 0.05)
    if len(fx) < 10 or (alpha > 0.1).sum() < 10:
        return None
    if cls != 1:  # a crack must stay a thin line, erosion an elongated mark (not a pit / blob)
        core = (alpha > 0.3).astype(np.uint8)
        yy, xx = np.where(core)
        if len(xx) < 6:
            return None
        P = np.stack([xx, yy], 1).astype(np.float32); P -= P.mean(0)
        major = np.linalg.eigh(np.cov(P.T))[1][:, 1]
        thick = 2 * float(cv2.distanceTransform(np.pad(core, 1), cv2.DIST_L2, 3).max())
        if np.ptp(P @ major) / max(thick, 1.0) < (6.0 if cls == 2 else 2.5):
            return None
    gx, gy = fx + cx - w // 2, fy + cy - h // 2
    if gx.min() < 0 or gy.min() < 0 or gx.max() >= W or gy.max() >= H:
        return None
    if cx - w // 2 < 0 or cy - h // 2 < 0 or cx - w // 2 + w > W or cy - h // 2 + h > H:
        return None
    sy_ = np.clip((gy * s).astype(int), 0, m.shape[0] - 1); sx_ = np.clip((gx * s).astype(int), 0, m.shape[1] - 1)
    if (allow[sy_, sx_] == 0).any() or (occ[gy, gx] > 0).any():
        return None
    if cls == 0:  # must not span the blade
        th = math.radians(ang)
        bw = 2 * float(geo["ridge"][min(int(cy * s), m.shape[0] - 1), min(int(cx * s), m.shape[1] - 1)]) / s
        if np.abs((fx - w / 2) * -math.sin(th) + (fy - h / 2) * math.cos(th)).max() * 2 > 0.22 * bw:
            return None
    return ratio, alpha, cx, cy, L, ang, prm, info


def coarse_vis(img, ratio, alpha, cx, cy):
    """Visibility (75th pct Lab dE inside the footprint) of the plain ratio composite: SDXL keeps the defect core,
    so a composite that is too faint here is rejected before spending SDXL calls on it."""
    h, w = alpha.shape
    x0, y0 = cx - w // 2, cy - h // 2
    crop = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
    comp = crop * (1 + alpha[..., None] * (ratio - 1))
    dE = np.linalg.norm(cd.lab(comp) - cd.lab(crop), axis=2)[alpha > 0.1]
    return float(np.percentile(dE, 75)) if len(dE) else 0.0


def halo(v, foot_px):
    """Area SDXL made clearly brighter than the plain composite (light streaks / halos that are not in the
    template), relative to the defect footprint."""
    dL = cd.lab(v["out"])[..., 0] - cd.lab(v["coarse"])[..., 0]
    return float((cv2.GaussianBlur(dL, (0, 0), 1.0) > 12).sum() / max(foot_px, 1))


def place_class(sd, cls, out, n, pool, geo, occ, rng, ref_blur, strength, n_cand, stats):
    """Blend n defects of class cls onto out, each from a different template of pool (donor templates in
    preference order). Returns (out, annots, vis, occ) or None."""
    use_class(cls)
    annots, vis = [], []
    prev = None
    blends = 0
    occ = occ.copy()
    used = set()
    for i in range(n):
        order = [t for t in pool if t["src"] not in used] + [t for t in pool if t["src"] in used]
        done = False
        for t in order[:8]:
            tb = 0
            for tries in range(60):
                c = candidate(cls, t, out, geo, occ, rng, prev, tries)
                if c is None:
                    stats["nocand"] += 1
                    continue
                ratio, alpha, cx, cy, L, ang, prm, info = c
                ratio, alpha, sig = match_sharpness(out, ratio, alpha, cx, cy, ref_blur, SIG_MAX[cls])
                if coarse_vis(out, ratio, alpha, cx, cy) < MIN_VIS + 1:
                    stats["faint"] += 1
                    continue
                if blends >= 6 + 4 * n:
                    return None
                blends += 1; tb += 1
                res = cd.blend_defect(sd, out, ratio, alpha, cx, cy, rng, strength, n_cand, keep=0.0)
                if res is not None:
                    bright = halo(res[4], (alpha > 0.1).sum())
                    res[3]["bright"] = round(bright, 2)
                    if res[3]["vis"] < MIN_VIS or bright > 0.15:
                        res = None
                if res is None:
                    stats["blendfail"] += 1
                    if tb >= 3:
                        break
                    continue
                out, foot, repaint, binfo, v = res
                done = True
                break
            if done:
                break
        if not done:
            return None
        used.add(t["src"])
        yy, xx = np.where(foot > 0)
        rect = cv2.minAreaRect(np.stack([xx, yy], 1).astype(np.float32))
        rect = (rect[0], (rect[1][0] * 1.06 + 3, rect[1][1] * 1.06 + 3), rect[2])
        box = cv2.boxPoints(rect)
        box[:, 0] = np.clip(box[:, 0], 0, out.shape[1] - 1); box[:, 1] = np.clip(box[:, 1], 0, out.shape[0] - 1)
        occ |= cv2.dilate(repaint, np.ones((15, 15), np.uint8))
        prev = (cx, cy, info.get("blade_axis", 0), L, info.get("mode"))
        annots.append(dict(cls=cls, poly=box.astype(float), template=t["src"], length=round(L, 1), cx=cx, cy=cy,
                           blur_sigma=sig, **info, **prm, **binfo))
        vis.append(v)
    return out, annots, vis, occ


# ------------------------------------------------------------------ 4. generate
class Bank:
    def __init__(self, sp):
        self.sp = sp
        self.hosts, self.meta = load_prep(sp)
        self.cache = {}

    def templates(self, file, cls):
        out = []
        for k, b in self.meta.items():
            if b["file"] == file and b["cls"] == cls and b["ok"]:
                if k not in self.cache:
                    z = np.load(PREP / "bank" / self.sp / f"{k}.npz")
                    t = dict(b, ratio=z["ratio"].astype(np.float32), alpha=z["alpha"].astype(np.float32),
                             src=f"{self.sp}/{file}#{int(k)}")
                    core = t["alpha"] > 0.5
                    if core.sum() < 5:
                        core = t["alpha"] > 0.5 * t["alpha"].max()
                    t["core"] = core; t["pca"] = pca(core)
                    self.cache[k] = t
                out.append(self.cache[k])
        return out

    def donors(self, cls, host, maxside, blade_w, rng):
        """Donor images of cls (not the host), those whose templates need little upscaling first."""
        files = sorted({b["file"] for b in self.meta.values() if b["cls"] == cls and b["ok"] and b["file"] != host})
        files = [files[i] for i in rng.permutation(len(files))]
        def up(f):
            ups = []
            for b in self.meta.values():
                if b["file"] == f and b["cls"] == cls and b["ok"]:
                    want = b["long_rel"] * maxside if cls == 1 else 0.25 * blade_w
                    ups.append(want / max(b["Lt"], 1))
            return min(ups)
        good = [f for f in files if up(f) <= 2.0]
        return good + [f for f in files if f not in good]


def box_crop(W, H, polys, rng):
    """Random crop (large images only) that keeps every existing box fully inside with a margin."""
    if max(W, H) < 2000 or rng.random() < 0.25:
        return None
    pts = np.vstack(polys)
    bx0, by0 = pts.min(0); bx1, by1 = pts.max(0)
    mg = 0.03 * max(W, H)
    for _ in range(30):
        a = rng.uniform(0.5, 0.9); ar = rng.uniform(0.85, 1.15)
        w = int(min(W, W * math.sqrt(a) * ar)); h = int(min(H, H * a * W / w))
        lx, hx = max(0, int(bx1 + mg - w)), min(W - w, int(bx0 - mg))
        ly, hy = max(0, int(by1 + mg - h)), min(H - h, int(by0 - mg))
        if lx <= hx and ly <= hy:
            return [int(rng.integers(lx, hx + 1)), int(rng.integers(ly, hy + 1)), w, h]
    return None


def write_outputs(sp, name, img, objs, coco, rows, job, extra):
    H, W = img.shape[:2]
    cv2.imwrite(str(OUT / "images" / sp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    iid = max((i["id"] for i in coco["images"]), default=-1) + 1
    coco["images"].append(dict(id=iid, file_name=f"{name}.jpg", width=W, height=H))
    yolo, obb, shapes = [], [], []
    for o in objs:
        c, p = o["cls"], o["poly"]
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        yolo.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        obb.append(f"{c} " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in p))
        coco["annotations"].append(dict(id=max((a["id"] for a in coco["annotations"]), default=-1) + 1, image_id=iid,
                                        category_id=c, iscrowd=0,
                                        bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                                        area=round(float((x1 - x0) * (y1 - y0)), 2),
                                        segmentation=[[round(float(v), 2) for v in p.ravel()]]))
        shapes.append(dict(label=LM[c], points=p.tolist(), group_id=None, description=o["desc"],
                           shape_type="oriented_rectangle", flags={}, mask=None))
    (OUT / "labels" / sp / f"{name}.txt").write_text("\n".join(yolo) + "\n")
    (OUT / "labels_obb" / sp / f"{name}.txt").write_text("\n".join(obb) + "\n")
    json.dump(dict(version="6.2.0", flags={}, shapes=shapes, imagePath=f"../../images/{sp}/{name}.jpg", imageData=None,
                   imageHeight=H, imageWidth=W), open(OUT / "labelme" / sp / f"{name}.json", "w"), ensure_ascii=False, indent=1)
    cls_all = sorted({o["cls"] for o in objs})
    rows.append(dict(file=f"{name}.jpg", split=sp, host=job["host"], classes="+".join(map(str, cls_all)),
                     n_boxes=len(objs), n_host=sum(o["orig"] for o in objs),
                     added="; ".join(f"{CLASSES[c]} x{k} from {d}" for c, k, d in extra["donors"]),
                     crop_xywh=extra["crop"], hflip=extra["flip"], seed_key=extra["seed"],
                     defects=json.dumps([{k: v for k, v in o.items() if k not in ("poly", "desc", "orig")}
                                         for o in objs if not o["orig"]], ensure_ascii=False)))


def review_image(host_img, out, objs, vis):
    def draw(im, only_orig):
        v = im.copy(); th = max(2, max(im.shape[:2]) // 400)
        for o in objs:
            if only_orig and not o["orig"]:
                continue
            col = (0, 220, 0) if o["orig"] else COL[o["cls"]]
            cv2.polylines(v, [np.round(o["poly"]).astype(np.int32)], True, col, th)
        return v
    f = 640 / max(host_img.shape[:2])
    a = cv2.resize(draw(host_img, True), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    b = cv2.resize(draw(out, False), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    top = np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b])
    rows = [top]
    for v in vis:  # host crop | coarse composite | SDXL blended, at 300 px each
        trip = [cv2.resize(v[k], (300, 300), interpolation=cv2.INTER_AREA if v[k].shape[0] > 300 else cv2.INTER_CUBIC)
                for k in ("crop", "coarse", "out")]
        r = np.hstack([trip[0], np.full((300, 4, 3), 255, np.uint8), trip[1], np.full((300, 4, 3), 255, np.uint8), trip[2]])
        pad = np.full((300, top.shape[1] - r.shape[1], 3), 255, np.uint8) if r.shape[1] < top.shape[1] else None
        rows.append(np.hstack([r, pad]) if pad is not None else r[:, :top.shape[1]])
    return np.vstack(rows)


def generate(limit=0, only=None, reseed=0, strength=0.5, n_cand=3, splits=None):
    jobs = json.loads((OUT / "plan.json").read_text())
    for d in ("images", "labels", "labels_obb", "labelme", "review"):
        for sp in SPLITS:
            (OUT / d / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "annotations").mkdir(exist_ok=True)
    sd = cd.SDXL()
    for sp in splits or SPLITS:
        bank = Bank(sp)
        src = {im["file"]: im for im in load_split(sp)}
        cj = OUT / "annotations" / f"instances_{sp}.json"
        coco = json.loads(cj.read_text()) if cj.exists() else dict(images=[], annotations=[], categories=[
            dict(id=i, name=n, supercategory="defect") for i, n in enumerate(CLASSES)])
        mp = OUT / f"file_mapping_{sp}.csv"
        rows = list(csv.DictReader(open(mp, encoding="utf-8"))) if mp.exists() else []
        done_names = {Path(i["file_name"]).stem for i in coco["images"]}
        made = 0
        for job in jobs[sp]:
            name = job["name"]
            if only is not None and name not in only:
                continue
            if only is None and name in done_names:
                continue  # resume
            if limit and made >= limit:
                break
            # drop a previous version of this image
            drop = {i["id"] for i in coco["images"] if Path(i["file_name"]).stem == name}
            coco["images"] = [i for i in coco["images"] if i["id"] not in drop]
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] not in drop]
            rows = [r for r in rows if Path(r["file"]).stem != name]
            res = None
            for attempt in range(6):
                key = [SEED, zlib.crc32(name.encode()), reseed, attempt]
                rng = np.random.default_rng(key)
                res = synth_one(sd, bank, src[job["host"]], job, rng, strength, n_cand, sp)
                if res is not None:
                    res[3]["seed"] = "-".join(map(str, key))
                    break
                print(f"  {name}: attempt {attempt} failed", flush=True)
            if res is None:
                print(f"FAILED {sp} {name}", flush=True)
                continue
            img, objs, vis, extra, host_img = res
            write_outputs(sp, name, img, objs, coco, rows, job, extra)
            cv2.imwrite(str(OUT / "review" / sp / f"{name}.jpg"), review_image(host_img, img, objs, vis),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            cj.write_text(json.dumps(coco, ensure_ascii=False))
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(mp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
            made += 1
            print(f"{time.strftime('%H:%M:%S')} {sp} {name} classes={sorted({o['cls'] for o in objs})} "
                  f"boxes={len(objs)} {extra['donors']}", flush=True)


def synth_one(sd, bank, im, job, rng, strength, n_cand, sp):
    img = imread(SRC / "images" / sp / im["file"])
    H0, W0 = img.shape[:2]
    stem = Path(im["file"]).stem
    fm = cv2.imread(str(PREP / "masks" / sp / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    sf = bank.hosts[im["file"]]["scale"]
    polys = [p.copy() for _, p, _ in im["objs"]]
    win = box_crop(W0, H0, polys, rng) or [0, 0, W0, H0]
    flip = bool(rng.random() < 0.5)
    x, y, w, h = win
    img = img[y:y + h, x:x + w]
    img = np.ascontiguousarray(img[:, ::-1]) if flip else img.copy()
    objs = []
    for (c, p, aid) in im["objs"]:
        q = p - [x, y]
        if flip:
            q[:, 0] = w - q[:, 0]
        q[:, 0] = np.clip(q[:, 0], 0, w - 1); q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        objs.append(dict(cls=c, poly=q, orig=True, desc=f"original box of {sp}/{im['file']}#{aid}"))
    geo = geometry(*crop_mask(fm, sf, win, flip, img.shape[:2]))
    if geo is None:
        return None
    H, W = img.shape[:2]
    occ = np.zeros((H, W), np.uint8)
    mg = int(0.02 * max(H, W) + 5)
    for o in objs:
        cv2.fillPoly(occ, [np.round(o["poly"]).astype(np.int32)], 1)
    occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1, 2 * mg + 1)))
    orig_mask = np.zeros((H, W), np.uint8)
    for o in objs:
        cv2.fillPoly(orig_mask, [np.round(o["poly"]).astype(np.int32)], 1)
    ref = host_blur(img, [o["poly"] for o in objs])
    host_img = img.copy()
    out = img
    vis, donors = [], []
    stats = Counter()
    for c in sorted((int(k) for k in job["add"]), key=lambda c: (0, 2, 1).index(c)):  # most constrained first
        n = job["add"][str(c)]
        pool, seen = [], set()
        for dfile in bank.donors(c, im["file"], max(H, W), geo["blade_w"], rng)[:10]:
            tp = bank.templates(dfile, c)
            for j in rng.permutation(len(tp)):
                if tp[j]["src"] not in seen:
                    seen.add(tp[j]["src"]); pool.append(tp[j])
        # different donor images first, then further templates of the same donors
        first, rest, fd = [], [], set()
        for t in pool:
            (rest if t["file"] in fd else first).append(t); fd.add(t["file"])
        res = place_class(sd, c, out, n, first + rest, geo, occ, rng, ref, strength, n_cand, stats)
        if res is None:
            print(f"    class {c} x{n} failed {dict(stats)}", flush=True)
            return None
        out, annots, v, occ = res
        vis += v
        donors.append((c, n, ", ".join(sorted({a["template"].split("/", 1)[1].split("#")[0] for a in annots}))))
        for a in annots:
            objs.append(dict(a, orig=False, desc=f"AI-blended synthetic from {a['template']}"))
    # host defects must be untouched
    diff = np.abs(out.astype(np.int16) - host_img.astype(np.int16)).max(2)
    if (diff[orig_mask > 0] > 3).mean() > 0.01:
        print("  host defect pixels changed", flush=True)
        return None
    return out, objs, vis, dict(donors=donors, crop=win, flip=flip, ref_blur=ref), host_img


# ------------------------------------------------------------------ 5. check
def check():
    import shutil
    errs, table = [], []
    for sp in SPLITS:
        cj = OUT / "annotations" / f"instances_{sp}.json"
        if not cj.exists():
            continue
        g = json.loads(cj.read_text())
        by = defaultdict(list)
        for a in g["annotations"]:
            by[a["image_id"]].append(a)
        combos, boxes, added = Counter(), Counter(), Counter()
        for d in ("vis", "labelme_view"):
            shutil.rmtree(OUT / d / sp, ignore_errors=True)
            (OUT / d / sp).mkdir(parents=True)
        for im in g["images"]:
            stem = Path(im["file_name"]).stem
            img = cv2.imread(str(OUT / "images" / sp / im["file_name"]))
            if img is None or img.shape[:2] != (im["height"], im["width"]):
                errs.append(f"{sp}/{stem}: image missing or wrong size"); continue
            W, H = im["width"], im["height"]
            yolo = [l.split() for l in (OUT / "labels" / sp / f"{stem}.txt").read_text().split("\n") if l.strip()]
            obb = [l.split() for l in (OUT / "labels_obb" / sp / f"{stem}.txt").read_text().split("\n") if l.strip()]
            lm = json.loads((OUT / "labelme" / sp / f"{stem}.json").read_text())
            anns = by.get(im["id"], [])
            if not (len(yolo) == len(obb) == len(anns) == len(lm["shapes"])):
                errs.append(f"{sp}/{stem}: box count differs between formats")
            for y, ob_, a, s in zip(yolo, obb, anns, lm["shapes"]):
                p = np.array(list(map(float, ob_[1:]))).reshape(4, 2) * [W, H]
                if not (int(y[0]) == int(ob_[0]) == a["category_id"] == LM.index(s["label"])):
                    errs.append(f"{sp}/{stem}: class differs between formats")
                if (p < -0.5).any() or (p[:, 0] > W + 0.5).any() or (p[:, 1] > H + 0.5).any():
                    errs.append(f"{sp}/{stem}: box outside image")
            cl = sorted({a["category_id"] for a in anns})
            if len(cl) < 2:
                errs.append(f"{sp}/{stem}: only classes {cl}")
            combos[tuple(cl)] += 1
            for a, s_ in zip(anns, lm["shapes"]):
                boxes[a["category_id"]] += 1
                added[a["category_id"]] += s_["description"].startswith("AI")
            v = img.copy(); th = max(2, max(W, H) // 600)
            for a, s in zip(anns, lm["shapes"]):
                col = COL[a["category_id"]] if s["description"].startswith("AI") else (0, 220, 0)
                cv2.polylines(v, [np.array(a["segmentation"][0]).reshape(-1, 2).astype(np.int32)], True, col, th)
            cv2.imwrite(str(OUT / "vis" / sp / f"{stem}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 88])
            shutil.copy2(OUT / "images" / sp / im["file_name"], OUT / "labelme_view" / sp / im["file_name"])
            lm["imagePath"] = im["file_name"]
            (OUT / "labelme_view" / sp / f"{stem}.json").write_text(json.dumps(lm, ensure_ascii=False, indent=1))
        table.append((sp, len(g["images"]), sum(boxes.values()), dict(boxes), dict(added),
                      {"+".join(map(str, k)): n for k, n in sorted(combos.items())}))
    for r in table:
        print(*r)
    print("errors:", len(errs)); [print(" ", e) for e in errs[:40]]
    write_readme(table)
    return table


def write_readme(table):
    cn = lambda k: "+".join(CLASSES[int(c)] for c in k.split("+"))
    rows = "\n".join(f"| {sp} | {n} | {nb} | {nb - sum(ad.values())} | {sum(ad.values())} | "
                      + " / ".join(f"{bx.get(c, 0)}" for c in range(3)) + " | "
                      + ", ".join(f"{k}: {v}" for k, v in cb.items()) + " |"
                      for sp, n, nb, bx, ad, cb in table)
    src_train = len(json.loads((SRC / "annotations" / "instances_train.json").read_text())["annotations"])
    txt = f"""# blade_defect_det_mixgen (staging, not merged)

Multi-defect expansion of `blade_defect_det`: every image here contains **2 or 3 defect classes**
(0 leading_edge_erosion, 1 coating_detachment, 2 crack). Generated by `../build_mixgen.py`; merge into
`blade_defect_det` with `../merge_mixgen.py` after review.

## How the images were made
- **Host**: an image of the same split (real `blocky_*`/`slender_*`, or the already merged `cdgen_*`/`crackgen_*`),
  with its own defects and boxes kept unchanged (pixels inside its boxes are verified identical).
  Large hosts (>= 2000 px) get a random crop that keeps all boxes (75 %), and 50 % get a horizontal flip.
- **Added defects**: the classes the host lacks, taken from other images of the same split (donors): the defect
  is cut out as a colour-ratio / alpha template, reshaped (length, width, shear, elastic warp, rotation) and
  blended onto the host blade with SDXL inpainting (ratio composite, SDXL re-draws only the boundary band, sensor
  noise matched, box re-measured from the colour difference). Faint or re-shaped results are rejected.
  Each added defect in an image comes from a different template where possible.
  An image is therefore a combination of 2 or 3 dataset images (host + 1 or 2 donors).
- **Placement rules** (as in the single-class expansions): leading-edge erosion along the span on the leading-edge
  line or blade ridge, short and narrow; cracks as thin dark lines, mostly transverse, 0.12-0.8 x local blade
  width, sometimes in small clusters; coating detachment as blobs anywhere on the blade. New defects never
  overlap the host's defects. Sharpness of the new defect is matched to the host's own defects.
- **No cross-split sharing**: hosts, donors and templates come from the split the image belongs to.
- Hand-reviewed exclusions (bad blade masks / bad templates): `prep/exclude.json`.

## Counts
Train target: boxes in new images (host + added) = 1/5 of the current {src_train} train boxes.
Val / test target: one new image per existing image (image count doubled).

| split | images | boxes | host boxes | added boxes | boxes per class 0 / 1 / 2 | class combinations |
|---|---|---|---|---|---|---|
{rows}

## Files
- `images/ labels/ labels_obb/ labelme/ annotations/` same formats as `blade_defect_det`
- `labelme_view/{{split}}/` image + LabelMe json side by side: **open this folder in LabelMe to review / fix boxes**;
  `merge_mixgen.py` reads the boxes from here
- `vis/{{split}}/` host boxes in green, added boxes in class colour (orange erosion, blue detachment, red crack)
- `review/{{split}}/` top: host | result; one row per added defect: host crop | plain composite | SDXL result
- `file_mapping_{{split}}.csv` host, donors, crop / flip, seed and per-defect parameters
- `plan.json` host and added classes per image; `prep/` blade masks, template bank, review sheets

LabelMe labels: `Leading Edge Erosion`, `Coating Detachment`, `crack`. Box descriptions starting with
`original box of` are the host's own annotations; `AI-blended synthetic from` marks added defects.
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "plan", "generate", "check", "replace", "forget"])
    ap.add_argument("--drop", nargs="+", default=[], help="replace: planned output names to drop")
    ap.add_argument("--dry", action="store_true", help="replace: only show candidate hosts")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per split (quick look)")
    ap.add_argument("--only", nargs="+", help="re-generate only these output names")
    ap.add_argument("--reseed", type=int, default=0, help="new random stream for --only re-runs")
    ap.add_argument("--splits", nargs="+", choices=SPLITS)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--cand", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "plan":
        plan()
    elif a.cmd == "forget":
        forget(a.splits[0], set(a.drop))
    elif a.cmd == "replace":
        replace(a.splits[0], set(a.drop), a.dry, a.reseed)
    elif a.cmd == "generate":
        generate(a.limit, set(a.only) if a.only else None, a.reseed, a.strength, a.cand, a.splits)
    else:
        check()
