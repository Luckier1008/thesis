"""Remove marks / dirt inside the `cover` boxes of blade_defect_det_crack_aigen/labelme_view.

Per cover box (crack boxes are always hidden from the models and never changed):
  * strip along the blade edge: find the real silhouette near the box's outer side, detect dark marks inside
    (closing along the edge direction keeps shading and rim), fill only those pixels with native-res LaMa;
  * otherwise: blade part of the box (or the whole box when the blade mask is unreliable) filled by LaMa on a
    512 crop with the background replaced by extended blade colours, SDXL-inpaint high frequencies on top,
    grain matched to the surroundings and the colour step at the border removed.
Pixels outside the hole are restored from the original. Source is always the untouched backup
labelme_view_backup_before_cover/, so runs can be repeated.

  python repair_crack_cover.py preview [--only stem ...]   # -> cover_repair/marks/ + compare sheets
  python repair_crack_cover.py apply                       # write into labelme_view/, drop the cover shapes
Run with /home/cw0032/thesis/.venv-inpaint/bin/python.
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/cw0032/thesis/datasets/zipdata/self")
from repair_cover import Lama, SDXL, repair_image, overlay, MODELS, lama_tiled, noise_std  # noqa: E402
from synth_generate import blade_mask  # noqa: E402

GEN = Path("/home/cw0032/thesis/datasets/blade_defect_det_crack_aigen")
SRC = GEN / "labelme_view_backup_before_cover"
VIEW = GEN / "labelme_view"
WORK = GEN / "cover_repair"
SPLITS = ("train", "val", "test")


def grow_blade(img):
    """Heuristic blade mask grown into the shaded side of the blade: smooth, edge-free pixels connected to it.
    The blade silhouette is a strong edge, so the growth stops there (landscape is textured anyway)."""
    bm, sc = blade_mask(img)
    bm = (bm > 0).astype(np.uint8)
    sm = cv2.resize(img, bm.shape[::-1], interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(sm, (5, 5), 0), 20, 50), np.ones((3, 3), np.uint8))
    smooth = ((sd < 8) & (edges == 0)).astype(np.uint8)
    n, lab = cv2.connectedComponents(smooth, connectivity=4)
    hit = np.unique(lab[(bm > 0) & (smooth > 0)])
    grown = np.isin(lab, hit[hit > 0]).astype(np.uint8) | bm
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    res = []
    for m in (bm, grown):  # each filled: marks/dirt are textured and leave holes in the mask
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        res.append(cv2.drawContours(np.zeros_like(bm), cnts, -1, 1, -1))
    return res


def silhouette_side(img, pts, c, blade, ws=2048, margin=3):
    """Blade side of the blade silhouette along a strip-shaped cover box.

    The boxes drawn along a blade edge have their outer long side on the silhouette. The outer side is the one
    whose outside is mostly off the blade mask; the silhouette is then the sharpest straight line roughly parallel
    to it (angle +-3 deg) within a narrow band around it, or that side itself when no clear edge is there. Returns
    the full-resolution box part on the blade side (`margin` px off the line), or None for boxes inside the blade.
    """
    H, W = c.shape
    f = min(1.0, ws / max(H, W))
    sm = cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA)
    bs = cv2.resize(blade.astype(np.uint8), sm.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(np.float32)
    g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0) / 32, cv2.Scharr(g, cv2.CV_32F, 0, 1) / 32
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.asarray(pts, np.float32) * f)
    if rw < rh:
        rw, rh, ang = rh, rw, ang + 90
    if rw < 3 * rh:
        return None  # not a strip along an edge

    def line(o, da):
        a = np.deg2rad(ang + da)
        u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]])
        t = np.arange(-rw / 2 * 0.95, rw / 2 * 0.95, 1.5)
        xs = (cx + o * n[0] + t * u[0]).astype(np.float32); ys = (cy + o * n[1] + t * u[1]).astype(np.float32)
        ok = (xs >= 0) & (ys >= 0) & (xs < g.shape[1] - 1) & (ys < g.shape[0] - 1)
        return xs[ok][None], ys[ok][None], n

    def outside_blade(side):  # blade fraction in a band just outside the long side
        fr = []
        for o in np.arange(rh / 2 + 3, rh / 2 + 3 + max(6, 0.5 * rh), 1.0):
            xs, ys, _ = line(side * o, 0)
            if xs.size:
                fr.append(cv2.remap(bs, xs, ys, cv2.INTER_NEAREST).mean())
        return float(np.mean(fr)) if fr else 1.0

    fa, fb = outside_blade(-1), outside_blade(1)
    side = -1 if fa < fb else 1
    if min(fa, fb) > 0.6:
        return None  # box surrounded by blade
    e = side * rh / 2
    band = 0.2 * rh + 3
    best = (0.0, e, 0.0)
    cands = []
    for da in np.arange(-3, 3.01, 0.5):
        for o in np.arange(e - band, e + band, 0.5):
            xs, ys, n = line(o, da)
            if xs.size < 20:
                continue
            gn = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR)[0] * n[0] + cv2.remap(gy, xs, ys, cv2.INTER_LINEAR)[0] * n[1]
            sc = abs(float(np.median(gn)))  # a real silhouette is sharp all along its length
            cands.append((sc, o, da))
            if sc > best[0]:
                best = (sc, o, da)
    if best[0] >= 2.0:
        # a dark rim along the edge gives two edges; the silhouette is the outer one (towards the background)
        strong = [cd for cd in cands if cd[0] >= 0.5 * best[0] and abs(cd[2] - best[2]) <= 0.5]
        sc, o, da = max(strong, key=lambda cd: cd[1] * side)
    else:
        sc, o, da = 0.0, e, 0.0
    a = np.deg2rad(ang + da)
    n = np.array([-np.sin(a), np.cos(a)])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = ((xx - (cx + o * n[0]) / f) * n[0] + (yy - (cy + o * n[1]) / f) * n[1]) * side  # > 0: background side
    return c.astype(bool) & (d < -margin), ang + da


def dark_marks(img, region, blade, k_frac=0.03, dil=5, angle=None):
    """Dark marks / dirt inside `region`: pixels clearly darker than the morphological closing of the surface.

    Closing removes dark features narrower than the kernel and keeps the smooth shading of the blade (also its
    darkening towards the edge), so only spots, smudges and streak marks are selected. Off-blade pixels are set
    to white first so the background next to the silhouette cannot darken the closing.
    """
    H, W = region.shape
    f = 0.5
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    on = cv2.resize((region | blade).astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    g[~on] = 255
    k = int(max(9, k_frac * min(H, W) * f)) | 1
    if angle is None:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    else:  # line along the edge: keeps what runs along it (rim, shading), removes what is short along it
        k = int(2 * k) | 1
        se = np.zeros((k, k), np.uint8)
        a = np.deg2rad(angle); r = k // 2
        cv2.line(se, (int(round(r - r * np.cos(a))), int(round(r - r * np.sin(a)))),
                 (int(round(r + r * np.cos(a))), int(round(r + r * np.sin(a)))), 1, 1)
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
    closed = cv2.GaussianBlur(closed, (0, 0), 2)
    diff = closed - g
    rs = cv2.resize(region.astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    hf = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    noise = float(np.median(np.abs(hf[rs])) * 1.4826) if rs.sum() > 100 else 2.0
    m = ((diff > max(5.0, 3.0 * noise)) & rs).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
    return (m > 0) & region


def region_hole(img, shapes):
    """Pixels to repair: the blade surface inside the cover boxes (crack boxes excluded).

    Blade = heuristic blade mask with its holes filled (marks and dirt are textured, so the raw mask leaves them
    out), pulled ~5 px inside the silhouette so the blade edge and the sky/sea/ground next to it stay untouched.
    A cover box that hardly overlaps the detected blade (e.g. on the red tip) is repaired as a whole.
    """
    H, W = img.shape[:2]
    defect = np.zeros((H, W), np.uint8)
    for s in shapes:
        if s["label"] != "cover":
            cv2.fillPoly(defect, [np.round(np.asarray(s["points"])).astype(np.int32)], 1)
    def full(m):  # ~1 working px (~5 px) inside the silhouette, at full resolution, without staircase edges
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32)
        return cv2.GaussianBlur(cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 2) > 0.5
    plain_s, grown_s = grow_blade(img)
    # convex hull of each grown blade part: dirt reaching the silhouette is textured and leaves the mask ragged
    # and the plain one: dirt on the silhouette leaves notches in it (a blade is locally convex)
    def hull(m):
        h = np.zeros_like(m)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] > 0.01 * m.size:
                cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.fillConvexPoly(h, cv2.convexHull(np.vstack(cnts)), 1)
        return h | m
    plain, grown = full(hull(plain_s)), full(hull(grown_s))
    plain_raw, raw = full(plain_s), full(grown_s)  # path decisions use the masks before the hull
    blade = plain.copy()
    hole = np.zeros((H, W), np.uint8)
    raw_ctx = np.zeros((H, W), np.uint8)
    marks_only = np.zeros((H, W), np.uint8)
    for s in shapes:
        if s["label"] != "cover":
            continue
        c = np.zeros((H, W), np.uint8)
        cv2.fillPoly(c, [np.round(np.asarray(s["points"])).astype(np.int32)], 1)
        cb = c.astype(bool)
        # plain mask first; if it misses the box (shaded side of the blade) the grown one; else the whole box
        if (cb & plain_raw).sum() >= 0.3 * cb.sum():
            sil = silhouette_side(img, s["points"], c, plain)
            if sil is not None:
                # strip along the blade edge: remove only the marks, keep the surface, its shading and the rim
                on = dark_marks(img, sil[0], plain, angle=sil[1])
                marks_only |= on.astype(np.uint8)
            else:
                on = cb & plain
        elif (cb & raw).sum() >= 0.75 * cb.sum():
            # shaded side of the blade, missed by the plain mask but reached by the grown one
            r = int(0.25 * min(H, W))
            blade |= grown & (cv2.dilate(c, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0)
            on = cb & grown
        elif (cb & raw).sum() >= 0.3 * cb.sum():
            # mostly dirt the masks cannot see (it reaches the silhouette, which there is hardly darker than the
            # background): the box border is the best silhouette estimate, repair the whole box
            on = cb
        else:
            on = cb  # box off the detected blade (e.g. the red tip): repaired with the original image as context
            raw_ctx |= c
        hole |= on.astype(np.uint8)
    hole &= (cv2.dilate(defect, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    return hole, defect, blade, raw_ctx, marks_only


def bg_extend(img, blade):
    """Image with everything off the blade replaced by blade colours pushed outward (Telea, at low resolution),
    so the inpainting models only ever see blade surface around a hole that touches the blade edge."""
    H, W = img.shape[:2]
    f = 384 / max(H, W)
    sm = cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA)
    bs = cv2.resize(blade.astype(np.uint8), sm.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    bs = cv2.erode(bs, np.ones((3, 3), np.uint8))
    ext = cv2.inpaint(sm, (bs == 0).astype(np.uint8), 9, cv2.INPAINT_TELEA)
    ext = cv2.resize(cv2.GaussianBlur(ext, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.where(blade[..., None], img, ext)


def match_boundary(fill, orig, h, ok, tol=20.0):
    """Remove the low-frequency colour step between the fill and the original along the hole border.

    The step is measured as local means on both sides of the border (original just outside, fill just inside),
    only where the outside is clean blade and the step is small (large steps are background, not shading), then
    spread smoothly into the hole and faded out towards its middle.
    """
    hb = h > 0
    thick = float(cv2.distanceTransform(h, cv2.DIST_L2, 3).max())
    s1 = max(4.0, 0.15 * thick)
    k = int(2 * s1) | 1
    outer = (cv2.dilate(h, np.ones((k, k), np.uint8)) > 0) & ~hb & ok
    outer &= cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 3) > 8  # off the blade border
    inner = hb & (cv2.erode(h, np.ones((k, k), np.uint8)) == 0)
    if outer.sum() < 50:
        return fill

    def nmean(x, m, sig):
        w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sig)
        return cv2.GaussianBlur(x * m[..., None], (0, 0), sig) / np.maximum(w, 1e-4)[..., None], w

    o_m, wo = nmean(orig, outer, 2 * s1)
    f_m, wf = nmean(fill, inner, 2 * s1)
    band = (cv2.dilate(h, np.ones((k, k), np.uint8)) > 0) & (wo > 0.05) & (wf > 0.05)
    delta = o_m - f_m
    band &= np.abs(delta).max(2) < tol
    if band.sum() < 50:
        return fill
    s2 = max(8.0, 0.35 * thick)
    corr, w = nmean(delta, band, s2)
    corr *= np.clip(w / 0.05, 0, 1)[..., None]
    dist = cv2.distanceTransform(h, cv2.DIST_L2, 3)
    fade = np.exp(-dist / s2)[..., None]
    return np.where(hb[..., None], fill + corr * fade, fill)


def fill_marks(img, out, marks, defect, lama, seed):
    """LaMa at native resolution in overlapping windows on the mark pixels only (crack boxes hidden from it),
    grain matched to the surface around, 1 px feather."""
    if marks.sum() == 0:
        return out
    m = marks.astype(np.uint8)
    hide = (m | cv2.dilate(defect, np.ones((9, 9), np.uint8))).astype(np.uint8)
    work = out.copy()
    lama_tiled(lama, work, hide, m.copy(), 512)
    f = work.astype(np.float32)
    ring = ((cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0) & (m == 0) & (defect == 0)).astype(np.uint8)
    std = noise_std(out, ring, np.median(f[m > 0], 0))
    add = np.sqrt(np.maximum(std ** 2 - noise_std(work, m) ** 2, 0))
    f += np.random.default_rng(seed).normal(0, 1, f.shape[:2] + (1,)).astype(np.float32) * add
    a = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0) * 1.5, 0, 1)[..., None] * (m[..., None] > 0)
    res = np.clip(a * f + (1 - a) * out.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
    return np.where(m[..., None] > 0, res, out)


def fill_hole(img, shapes, hole, defect, blade, raw_ctx, lama, sdxl, strength, seed, ctx=2.2, marks_only=None):
    """Per cover box: square crop, LaMa (512) fills structure + shading, SDXL adds surface texture (high
    frequencies only, so colours cannot drift), grain matched to the surroundings, feather inside the hole."""
    H, W = img.shape[:2]
    rng = np.random.default_rng(seed)
    see = bg_extend(img, blade)
    out = img.copy()
    hide = cv2.dilate(defect, np.ones((9, 9), np.uint8))
    for k, s in enumerate(sh for sh in shapes if sh["label"] == "cover"):
        pts = np.asarray(s["points"], np.float32)
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = int(min(max(max(x1 - x0, y1 - y0) * ctx, 160), H, W))
        sx = int(np.clip(cx - side / 2, 0, W - side)); sy = int(np.clip(cy - side / 2, 0, H - side))
        sl = (slice(sy, sy + side), slice(sx, sx + side))
        c = np.zeros((H, W), np.uint8)
        cv2.fillPoly(c, [np.round(pts).astype(np.int32)], 1)
        h = (c & hole)[sl]
        if marks_only is not None:
            h = h & (marks_only[sl] == 0)  # mark pixels of edge strips are done below
        if h.sum() == 0:
            continue
        cur = out[sl] if (c & raw_ctx).any() else np.where(blade[sl][..., None], out[sl], see[sl])  # earlier repairs visible
        m = ((h > 0) | (hide[sl] > 0)).astype(np.uint8) * 255
        c512 = cv2.resize(cur, (512, 512), interpolation=cv2.INTER_AREA)
        m512 = cv2.dilate(cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
        fill = cv2.resize(lama(c512, m512), (side, side), interpolation=cv2.INTER_CUBIC)
        base = np.where(h[..., None] > 0, fill, cur).astype(np.float32)
        if sdxl is not None:
            b1024 = cv2.resize(base.clip(0, 255).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_CUBIC)
            h1024 = cv2.GaussianBlur(cv2.resize(h * 255, (1024, 1024), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
            gen = cv2.resize(sdxl(b1024, h1024, strength, seed + k), (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
            sig = max(side / 160, 1.5)
            hi = np.clip(gen - cv2.GaussianBlur(gen, (0, 0), sig), -5, 5)
            base = cv2.GaussianBlur(base, (0, 0), sig) * (h[..., None] > 0) + base * (h[..., None] == 0) + hi * (h[..., None] > 0)
        orig = img[sl]
        base = match_boundary(base, orig.astype(np.float32), h, blade[sl] & (hide[sl] == 0))
        ring = ((cv2.dilate(h, np.ones((15, 15), np.uint8)) > 0) & (h == 0) & (defect[sl] == 0) & blade[sl]).astype(np.uint8)
        ref = np.median(base[h > 0], 0)
        std = noise_std(orig, ring, ref)
        have = noise_std(base.clip(0, 255).astype(np.uint8), h)
        add = np.sqrt(np.maximum(std ** 2 - have ** 2, 0))
        base = base + rng.normal(0, 1, base.shape[:2] + (1,)).astype(np.float32) * add
        dist = cv2.distanceTransform(h, cv2.DIST_L2, 3)
        a = np.clip(dist / 2.0, 0, 1)[..., None] * (h[..., None] > 0)
        out[sl] = np.clip(a * base + (1 - a) * out[sl].astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
    if marks_only is not None:
        out = fill_marks(img, out, (hole > 0) & (marks_only > 0), defect, lama, seed)
    keep = hole == 0
    out[keep] = img[keep]
    return out


def items():
    for sp in SPLITS:
        for j in sorted((SRC / sp).glob("*.json")):
            ann = json.loads(j.read_text(encoding="utf-8"))
            if any(s["label"] == "cover" for s in ann["shapes"]):
                yield sp, j, ann


def preview(strength, seed, only=None):
    lama = Lama(str(MODELS / "lama/big-lama.pt"))
    sdxl = SDXL()
    for v in ("marks", "compare"):
        (WORK / v).mkdir(parents=True, exist_ok=True)
    for sp, j, ann in items():
        if only and j.stem not in only:
            continue
        img = cv2.imread(str(j.with_suffix(".jpg")))
        hole, defect, blade, raw_ctx, marks_only = region_hole(img, ann["shapes"])
        res = {"marks": fill_hole(img, ann["shapes"], hole, defect, blade, raw_ctx, lama, sdxl, strength, seed,
                                  marks_only=marks_only)}
        hv = img.copy(); hv[hole > 0] = (0, 0, 255)
        for k, r in res.items():
            cv2.imwrite(str(WORK / k / f"{j.stem}.png"), r)
        H, W = img.shape[:2]
        ov = overlay(img, ann["shapes"])
        tiles = []
        for s in ann["shapes"]:
            if s["label"] != "cover":
                continue
            p = np.asarray(s["points"]); x0, y0 = p.min(0); x1, y1 = p.max(0)
            pad = max(x1 - x0, y1 - y0) * 0.8 + 20
            a, b = int(max(0, x0 - pad)), int(max(0, y0 - pad)); c, e = int(min(W, x1 + pad)), int(min(H, y1 + pad))
            row = [ov[b:e, a:c], img[b:e, a:c], hv[b:e, a:c], res["marks"][b:e, a:c]]
            row = [cv2.resize(t, (300, 300), interpolation=cv2.INTER_CUBIC) for t in row]
            tiles.append(np.hstack(row))
        sheet = np.vstack(tiles)
        cv2.putText(sheet, f"{sp}/{j.stem}  annot | orig | repair mask | result", (4, 16), 0, 0.5, (0, 255, 255), 1)
        cv2.imwrite(str(WORK / "compare" / f"{sp}_{j.stem}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("done", sp, j.stem, flush=True)


def apply(mode, picks):
    n = 0
    for sp, j, ann in items():
        m = picks.get(j.stem, mode)
        r = cv2.imread(str(WORK / m / f"{j.stem}.png"))
        assert r is not None, (j.stem, m)
        cv2.imwrite(str(VIEW / sp / f"{j.stem}.jpg"), r, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ann = dict(ann, shapes=[s for s in ann["shapes"] if s["label"] != "cover"])
        (VIEW / sp / j.name).write_text(json.dumps(ann, ensure_ascii=False, indent=1), encoding="utf-8")
        n += 1
        print(sp, j.stem, m)
    print(n, "images repaired")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "apply"])
    ap.add_argument("--strength", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["marks", "lama", "sdxl"], default="marks")
    ap.add_argument("--only", nargs="*", default=None, help="preview only these stems")
    ap.add_argument("--pick", nargs="*", default=[], help="per-image override, e.g. crackgen_slender_0093=lama")
    a = ap.parse_args()
    if a.cmd == "preview":
        preview(a.strength, a.seed, set(a.only) if a.only else None)
    else:
        apply(a.mode, dict(p.split("=") for p in a.pick))
