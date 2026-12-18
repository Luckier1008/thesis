"""Val / test multi-defect expansion with leading-edge erosion kept where it really is (`mixgen_*`, second batch).

Rules (on top of build_mixgen.py, whose SDXL blend / templates / placement code is reused):
  * Leading-edge erosion is NEVER pasted. Every new image that contains erosion is an existing erosion image of the
    split (its erosion pixels and boxes untouched); only coating detachment and / or cracks are added to it.
    Images without erosion combine coating detachment and cracks (detachment host + cracks, crack host + detachment).
  * On erosion hosts the new defects are placed relative to the erosion: a band along the leading-edge line through
    every erosion box (oriented with the box / local blade axis) is kept free, so nothing new sits on the leading
    edge and the erosion stays the only defect there. On every host new defects keep away from the blade edges
    (relative distance to the edge >= EDGE_REL) and from existing unlabelled marks (local colour deviation).
  * Blade masks of the erosion hosts (the automatic masks failed on most of them) are drawn by hand as polygons and
    refined with GrabCut (`masks` command, review sheet in prep/).
  * Quantities: after merging, every class count of val and test is doubled. New erosion boxes can only come from
    erosion hosts, so every usable erosion image is used (some large ones twice, other crop / flip) until the
    erosion boxes of the split are matched; detachment / crack counts are matched exactly by the planner.

  python build_mixgen_lee.py masks        # hand polygons -> GrabCut blade masks of erosion hosts + review sheet
  python build_mixgen_lee.py plan         # plan.json with exact per-class box targets
  python build_mixgen_lee.py generate [--limit N] [--only NAME ...] [--reseed K] [--splits val test]
  python build_mixgen_lee.py summary      # counts + labelme_view/
Run with /home/cw0032/thesis/.venv-inpaint/bin/python.  Output: datasets/blade_defect_det_mixgen_vt
"""
import argparse, json, math, shutil, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import build_mixgen as bm
from build_mixgen import cd, le, imread, crop_mask, geometry, host_blur, place_class, box_crop

SRC = bm.SRC
PREP = bm.PREP  # template bank, automatic masks, exclusions of the first batch
OUT = bm.ROOT / "blade_defect_det_mixgen_vt"
MASKS = OUT / "masks"
SPLITS = ["val", "test"]
EDGE_REL = 0.3  # new defects: distance to blade edge / local half width
SEED = 4021

# Hand-drawn blade polygons (x, y as fractions of image width / height) of the erosion hosts.
POLY = {
    "val": {
        "blocky_0003": [(0.49, 0), (0.57, 0), (0.94, 1), (0.84, 1)],
        "blocky_0020": [(0.43, 0), (0.58, 0), (0.34, 1), (0.13, 1)],
        "blocky_0033": [(0, 0.22), (0.5, 0.27), (0.8, 0.36), (0.97, 0.5), (0.85, 0.65), (0.6, 0.95), (0.55, 1), (0, 1)],
        "blocky_0035": [(0, 0.76), (0.9, 0), (1, 0), (1, 0.18), (0.2, 1), (0, 1)],
        "blocky_0047": [(0, 0.7), (0.9, 0), (1, 0), (1, 0.27), (0, 0.94)],
        "blocky_0086": [(0.52, 0), (0.61, 0), (0.33, 1), (0.25, 1)],
        "blocky_0133": [(0.47, 0), (0.77, 0), (0.69, 1), (0.42, 1)],
        "blocky_0143": [(0, 0.1), (1, 0.58), (1, 0.71), (0, 0.21)],
        "blocky_0155": [(0.41, 0), (0.72, 0), (0.6, 1), (0.33, 1)],
        "blocky_0022": [(0.295, 0), (0.76, 0), (0.76, 1), (0.29, 1)],
    },
    "test": {
        "blocky_0019": [(0.37, 0), (0.55, 0), (0.92, 1), (0.78, 1)],
        "blocky_0062": [(0.29, 0), (0.35, 0), (0.78, 1), (0.70, 1)],
        "blocky_0088": [(0.13, 0), (0.2, 0), (0.67, 1), (0.59, 1)],
        "blocky_0106": [(0.24, 0), (0.76, 0), (0.75, 0.8), (0.74, 1), (0.34, 1), (0.33, 0.8), (0.31, 0.6), (0.27, 0.35)],
        "blocky_0136": [(0.37, 0), (0.64, 0), (0.64, 1), (0.38, 1)],
        "blocky_0141": [(0.3, 0), (0.7, 0), (0.53, 1), (0.22, 1)],
        "blocky_0152": [(0.35, 0), (0.6, 0), (0.62, 0.3), (0.55, 0.7), (0.47, 1), (0.17, 1)],
        "blocky_0225": [(0.4, 0), (0.52, 0), (0.6, 1), (0.48, 1)],
        "blocky_0184": [(0.03, 0), (0.44, 0), (0.6, 1), (0.2, 1)],
    },
}
# erosion images whose blade is too thin (< ~40 px) to take another defect
SKIP = {"val": ["blocky_0059", "blocky_0094"], "test": ["blocky_0076", "blocky_0099", "blocky_0104"]}
# cdgen images made from an erosion image show its (unlabelled) erosion: never hosts
BAD_HOST = {"val": ["cdgen_blocky_0022"], "test": ["cdgen_blocky_0184", "cdgen_blocky_0118", "cdgen_blocky_0239"]}
# (test cdgen_blocky_0118 / 0239: cracks could not be placed in the first batch)


def base_of(stem):
    return stem.split("gen_", 1)[1] if "gen_" in stem else stem


def spread(stems, rng):
    """Random order with one image per background first (cdgen_X / crackgen_X share X's background)."""
    order = [stems[i] for i in rng.permutation(len(stems))]
    first, later, seen = [], [], set()
    for s in order:
        (later if base_of(s) in seen else first).append(s); seen.add(base_of(s))
    return first + later


def labels(sp):
    """{stem: (file, Counter(cls))} of the current dataset split."""
    files = {p.stem: p.name for p in (SRC / "images" / sp).iterdir()}
    out = {}
    for f in (SRC / "labels" / sp).glob("*.txt"):
        out[f.stem] = (files[f.stem], Counter(int(l.split()[0]) for l in f.read_text().split("\n") if l.strip()))
    return out


# ------------------------------------------------------------------ masks of erosion hosts
def masks():
    hosts = {sp: json.loads((PREP / f"hosts_{sp}.json").read_text()) for sp in SPLITS}
    tiles = []
    for sp in SPLITS:
        (MASKS / sp).mkdir(parents=True, exist_ok=True)
        lab = labels(sp)
        for stem, poly in POLY[sp].items():
            file = lab[stem][0]
            img = imread(SRC / "images" / sp / file)
            sf = hosts[sp][file]["scale"]
            s = cv2.resize(img, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA)
            h, w = s.shape[:2]
            P = np.round(np.array(poly) * [w - 1, h - 1]).astype(np.int32)
            pm = np.zeros((h, w), np.uint8); cv2.fillPoly(pm, [P], 1)
            dt = cv2.distanceTransform(pm, cv2.DIST_L2, 5)
            g = np.full((h, w), cv2.GC_BGD, np.uint8)
            band = max(4, int(0.25 * dt.max()))
            g[cv2.dilate(pm, np.ones((2 * band + 1,) * 2, np.uint8)) > 0] = cv2.GC_PR_BGD
            g[pm > 0] = cv2.GC_PR_FGD
            g[dt > 0.45 * dt.max()] = cv2.GC_FGD
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(s, g, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
            m = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n, cc, st, _ = cv2.connectedComponentsWithStats(m)
            if n > 1:
                k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                m = (cc == k).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # fill holes (marks on the blade)
            m = np.zeros_like(m); cv2.drawContours(m, cs, -1, 1, -1)
            cv2.imwrite(str(MASKS / sp / f"{stem}.png"), m * 255)
            t = s.copy(); t[m > 0] = (0.6 * t[m > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
            cv2.polylines(t, [P], True, (255, 0, 255), 2)
            for l in (SRC / "labels_obb" / sp / f"{stem}.txt").read_text().split("\n"):
                if l.strip():
                    v = l.split(); q = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
                    cv2.polylines(t, [q], True, bm.COL[int(v[0])], 2)
            f = 320 / max(h, w); t = cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 18, 320 - t.shape[0], 0, 320 - t.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
            cv2.putText(t, f"{sp}/{stem} {m.mean():.2f}", (2, 13), 0, 0.42, (0, 0, 0), 1); tiles.append(t)
    bm.sheets(tiles, 5, 4, OUT / "prep_masks")
    print("masks", len(tiles))


def mask_of(sp, file):
    p = MASKS / sp / f"{Path(file).stem}.png"
    return cv2.imread(str(p if p.exists() else PREP / "masks" / sp / f"{Path(file).stem}.png"), cv2.IMREAD_GRAYSCALE)


# ------------------------------------------------------------------ plan
def plan():
    rng = np.random.default_rng(SEED)
    jobs = {}
    for sp in SPLITS:
        lab = labels(sp)
        hosts, _ = bm.load_prep(sp)
        tot = Counter()
        for _, c in lab.values():
            tot.update(c)
        need = {c: tot[c] for c in range(3)}  # doubling: new boxes = current boxes
        # erosion hosts: every usable one once, then the largest images again until erosion is matched
        lee = [s for s, (f, c) in lab.items() if c[0] and s not in SKIP[sp]]
        assert set(lee) == set(POLY[sp]), (sp, set(lee) ^ set(POLY[sp]))
        lee_jobs = [s for s in sorted(lee)]
        got0 = sum(lab[s][1][0] for s in lee_jobs)
        big = sorted(lee, key=lambda s: (-(hosts[lab[s][0]]["scale"] < 0.5), lab[s][1][0], s))
        use = Counter(lee_jobs)
        for s in big:
            if got0 >= need[0]:
                break
            if got0 + lab[s][1][0] <= need[0]:
                lee_jobs.append(s); use[s] += 1; got0 += lab[s][1][0]
        assert got0 == need[0], (sp, got0, need[0])
        # coating detachment / crack hosts (automatic masks reviewed in the first batch)
        cdh = [s for s, (f, c) in lab.items() if set(c) == {1} and hosts[f]["ok"] and s not in BAD_HOST[sp]]
        ckh = [s for s, (f, c) in lab.items() if set(c) == {2} and hosts[f]["ok"] and s not in BAD_HOST[sp]]
        best = None
        for _ in range(20000):
            add = []
            for s in lee_jobs:  # erosion host + detachment and / or crack
                u = rng.random()
                a = {1: 1} if u < 0.4 else {2: 1} if u < 0.75 else {1: 1, 2: 1}
                add.append((s, a))
            got = Counter()
            for s, a in add:
                got.update(lab[s][1]); got.update(a)
            pc, pk = spread(cdh, rng)[::-1], spread(ckh, rng)[::-1]  # pop() takes from the end
            extra = []
            while got[1] < need[1] or got[2] < need[2]:
                r1, r2 = need[1] - got[1], need[2] - got[2]
                if r2 > 0 and (r2 >= r1 or not pk) and pc:  # detachment host + 1-2 cracks
                    s = pc.pop(); n = 1 if r2 - lab[s][1][2] <= 1 or rng.random() < 0.6 else 2
                    a = {2: n}
                elif pk:  # crack host + 1-2 detachments
                    s = pk.pop(); n = 1 if r1 <= 1 or rng.random() < 0.7 else 2
                    a = {1: n}
                else:
                    break
                extra.append((s, a)); got.update(lab[s][1]); got.update(a)
            err = sum(abs(got[c] - need[c]) for c in range(3))
            if best is None or (err, len(extra)) < best[0]:
                best = ((err, len(extra)), add + extra, dict(got))
            if err == 0 and len(extra) <= len(cdh) + len(ckh):
                break
        (err, _), lst, got = best
        seen = Counter()
        out = []
        for s, a in lst:
            u = seen[s]; seen[s] += 1
            out.append(dict(host=lab[s][0], add={str(c): n for c, n in a.items()}, use=u,
                            name=f"{bm.PREFIX}_{s}" + (f"_{u}" if u else ""), lee_host=bool(lab[s][1][0])))
        jobs[sp] = out
        combos = Counter(tuple(sorted(set(lab[Path(j['host']).stem][1]) | {int(c) for c in j["add"]})) for j in out)
        print(sp, "need", need, "planned", got, "error", err, "images", len(out), dict(combos))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(jobs, open(OUT / "plan.json", "w"), indent=1)


# ------------------------------------------------------------------ synthesis (build_mixgen.synth_one + rules)
def lee_band(objs, geo, H, W, local=False):
    """Free band along the leading-edge line through every erosion box (local: only around the box, used when the
    whole visible blade is the leading edge, e.g. seen edge-on; then only cracks are added)."""
    band = np.zeros((H, W), np.uint8)
    m, s = geo["m"], geo["s"]
    L = int(2 * math.hypot(H, W))
    for o in objs:
        if o["cls"] != 0:
            continue
        p = o["poly"].astype(np.float32)
        (cx, cy), (bw_, bh_), a = cv2.minAreaRect(p)
        long_ = max(bw_, bh_); short = min(bw_, bh_)
        sx, sy = min(int(cx * s), m.shape[1] - 1), min(int(cy * s), m.shape[0] - 1)
        ax = le.local_axis(m, sx, sy, geo["r_ax"])
        if long_ >= 2.0 * short or ax is None:  # elongated erosion lies along the edge
            e = p[1] - p[0] if np.linalg.norm(p[1] - p[0]) >= np.linalg.norm(p[2] - p[1]) else p[2] - p[1]
            th = math.atan2(float(e[1]), float(e[0]))
        else:
            th = math.radians(ax)
        bwl = 2 * float(geo["ridge"][sy, sx]) / s if m[sy, sx] else 2 * geo["hw"] / s
        half = max(1.5 * short, 0.3 * bwl, 12)
        d = np.array([math.cos(th), math.sin(th)]); n = np.array([-d[1], d[0]])
        c = np.array([cx, cy])
        if local:
            L = long_ / 2 + max(0.6 * bwl, 3 * short)
        q = np.array([c - L * d - half * n, c + L * d - half * n, c + L * d + half * n, c - L * d + half * n])
        cv2.fillPoly(band, [np.round(q).astype(np.int32)], 1)
    return band


def dirty_map(img, geo, H, W):
    """Existing unlabelled marks on the blade: local colour deviation from the surrounding blade surface."""
    s = geo["s"]
    sm = cv2.resize(img, (geo["m"].shape[1], geo["m"].shape[0]), interpolation=cv2.INTER_AREA)
    Lc = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)[:, :, 0]
    k = int(np.clip(0.8 * geo["hw"], 15, 255)) | 1
    med = cv2.medianBlur(Lc, k)
    d = (np.abs(Lc.astype(np.int16) - med.astype(np.int16)) > 14).astype(np.uint8) & geo["m"]
    if geo["m"].sum() > 100:  # wide dirt streaks (the median follows them): darker than the clean blade surface
        ref = np.percentile(Lc[geo["m"] > 0], 85)
        d |= ((Lc < ref - 30) & (geo["m"] > 0)).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = cv2.dilate(d, np.ones((9, 9), np.uint8))
    return cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)


def synth_one(sd, bank, im, job, rng, strength, n_cand, sp):
    img = imread(SRC / "images" / sp / im["file"])
    H0, W0 = img.shape[:2]
    fm = mask_of(sp, im["file"])
    sf = fm.shape[1] / W0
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
    dtn = geo["dt"] / np.maximum(geo["ridge"], 1)
    inner = ((dtn >= EDGE_REL) & (geo["m"] > 0)).astype(np.uint8)
    geo["er"] = inner & geo["er"]  # detachment: away from the edges
    geo["crack_zone"] = np.where(inner > 0)
    H, W = img.shape[:2]
    occ = np.zeros((H, W), np.uint8)
    mg = int(0.02 * max(H, W) + 5)
    for o in objs:
        cv2.fillPoly(occ, [np.round(o["poly"]).astype(np.int32)], 1)
    occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1, 2 * mg + 1)))
    zone = np.zeros(geo["m"].shape, np.uint8); zone[geo["crack_zone"]] = 1
    zone = cv2.resize(zone, (W, H), interpolation=cv2.INTER_NEAREST)
    band = lee_band(objs, geo, H, W)
    if any(o["cls"] == 0 for o in objs) and (zone & (1 - (occ | band))).sum() < 0.05 * zone.sum():
        assert "1" not in job["add"], "leading edge fills the blade: cracks only"
        band = lee_band(objs, geo, H, W, local=True)
    occ |= band | dirty_map(img, geo, H, W)
    orig_mask = np.zeros((H, W), np.uint8)
    for o in objs:
        cv2.fillPoly(orig_mask, [np.round(o["poly"]).astype(np.int32)], 1)
    ref = host_blur(img, [o["poly"] for o in objs])
    host_img = img.copy()
    out = img
    vis, donors = [], []
    stats = Counter()
    for c in sorted((int(k) for k in job["add"]), key=lambda c: (2, 1).index(c)):
        assert c != 0, "erosion is never pasted"
        n = job["add"][str(c)]
        pool, seen = [], set()
        for dfile in bank.donors(c, im["file"], max(H, W), geo["blade_w"], rng)[:10]:
            tp = bank.templates(dfile, c)
            for j in rng.permutation(len(tp)):
                if tp[j]["src"] not in seen:
                    seen.add(tp[j]["src"]); pool.append(tp[j])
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
    diff = np.abs(out.astype(np.int16) - host_img.astype(np.int16)).max(2)
    if (diff[orig_mask > 0] > 3).mean() > 0.01:
        print("  host defect pixels changed", flush=True)
        return None
    return out, objs, vis, dict(donors=donors, crop=win, flip=flip, ref_blur=ref), host_img


_candidate = bm.candidate


def candidate(cls, *args, **kw):
    """Cracks only darken, without a hue of their own (donor cracks could come out bluish on other blades)."""
    c = _candidate(cls, *args, **kw)
    if c is not None and cls == 2:
        ratio = c[0]
        g = ratio.mean(axis=2, keepdims=True) if ratio.ndim == 3 else ratio
        c = (np.repeat(g, 3, axis=2) if ratio.ndim == 3 else g,) + tuple(c[1:])
    return c


_local_axis = le.local_axis


def local_axis(m, x, y, r):
    """Blade axis; where the blade fills the window (wide blade), from a larger window, then from the blade edges."""
    for k in (1, 2, 4):
        a = _local_axis(m, x, y, r * k)
        if a is not None:
            return a
    key = (id(m), m.shape)
    if key not in _edge_ax:
        e = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        e[:2] = 0; e[-2:] = 0; e[:, :2] = 0; e[:, -2:] = 0  # blade edges, not the image border
        gy, gx = cv2.Sobel(m.astype(np.float32), cv2.CV_32F, 0, 1, ksize=5), cv2.Sobel(m.astype(np.float32), cv2.CV_32F, 1, 0, ksize=5)
        ys, xs = np.where(e > 0)
        if len(xs) < 20:
            _edge_ax[key] = None
        else:  # edge tangent = normal rotated; doubled-angle mean of the gradient directions
            th = np.arctan2(gy[ys, xs], gx[ys, xs])
            mth = 0.5 * math.atan2(np.sin(2 * th).sum(), np.cos(2 * th).sum())
            _edge_ax[key] = math.degrees(mth) + 90
    return _edge_ax[key]


_edge_ax = {}


def setup():
    le.local_axis = local_axis
    bm.le.local_axis = local_axis
    bm.candidate = candidate
    bm.OUT = OUT
    bm.SPLITS = SPLITS
    bm.SEED = SEED
    bm.synth_one = synth_one
    bm.MIN_VIS = 12.0


def summary():
    jobs = json.loads((OUT / "plan.json").read_text())
    for sp in SPLITS:
        done = {p.stem for p in (OUT / "labelme" / sp).glob("*.json")}
        cnt = Counter(); multi = Counter()
        vdir = OUT / "labelme_view" / sp
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True)
        for n in sorted(done):
            d = json.loads((OUT / "labelme" / sp / f"{n}.json").read_text())
            cnt.update(s["label"] for s in d["shapes"]); multi[len({s["label"] for s in d["shapes"]})] += 1
            d["imagePath"] = f"{n}.jpg"; d["imageData"] = None
            shutil.copy2(OUT / "images" / sp / f"{n}.jpg", vdir / f"{n}.jpg")
            (vdir / f"{n}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        todo = [j["name"] for j in jobs[sp] if j["name"] not in done]
        print(sp, "images", len(done), "/", len(jobs[sp]), dict(cnt), "classes/image", dict(multi), "todo", todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["masks", "plan", "generate", "summary"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--reseed", type=int, default=0)
    ap.add_argument("--splits", nargs="+", choices=SPLITS)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--cand", type=int, default=3)
    a = ap.parse_args()
    setup()
    if a.cmd == "masks":
        masks()
    elif a.cmd == "plan":
        plan()
    elif a.cmd == "generate":
        bm.generate(a.limit, set(a.only) if a.only else None, a.reseed, a.strength, a.cand, a.splits or SPLITS)
    else:
        summary()
