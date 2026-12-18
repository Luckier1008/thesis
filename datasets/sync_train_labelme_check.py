"""Align blade_defect_det train annotations with the hand-reviewed LabelMe json in blade_defect_det_train_labelme_check.

Source of truth: blade_defect_det_train_labelme_check/{stem}.json (oriented_rectangle shapes, edited in LabelMe).
Only images whose boxes differ from the current labels_obb/train are rewritten (labels/train, labels_obb/train,
annotations/instances_train.json, num_boxes in file_mapping.csv); the others stay byte-identical. Conversion is
the same as merge_mixgen.py. labels/train, labels_obb/train, annotations/, file_mapping.csv and README.md are
backed up first.

Dry run:  /home/cw0032/thesis/.venv-inpaint/bin/python sync_train_labelme_check.py
Apply:    /home/cw0032/thesis/.venv-inpaint/bin/python sync_train_labelme_check.py --apply
"""
import json, re, shutil, sys
from collections import Counter
from datetime import date
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DST = ROOT / "blade_defect_det"
SP = "val" if "--val" in sys.argv else "train"  # `--val`: the val split (blade_defect_det_val_labelme_check)
REV = ROOT / f"blade_defect_det_{SP}_labelme_check"
BAK = ROOT / f"blade_defect_det_backup_pre_{SP}_review"
SPLITS = tuple(sp for sp in ("train", "val", "test") if (DST / "images" / sp).is_dir())
LABEL_MAP = {"Leading Edge Erosion": 0, "Coating Detachment": 1, "crack": 2}
CLASSES = ["leading_edge_erosion", "coating_detachment", "crack"]
APPLY = "--apply" in sys.argv


def clip(v, hi):
    return min(max(v, 0.0), hi)


def read_txt(p):
    return [l.split() for l in p.read_text().split("\n") if l.strip()]


def count(split):
    boxes, imgs, multi = Counter(), 0, 0
    for f in (DST / "labels" / split).glob("*.txt"):
        imgs += 1
        cl = [int(ln.split()[0]) for ln in f.read_text().split("\n") if ln.strip()]
        boxes.update(cl)
        multi += len(set(cl)) >= 2
    return boxes, imgs, multi


def side_lengths(pts):
    return [((pts[i][0] - pts[i - 1][0]) ** 2 + (pts[i][1] - pts[i - 1][1]) ** 2) ** 0.5 for i in range(4)]


def main():
    imgs = sorted(p for p in (DST / "images" / SP).iterdir() if p.is_file())
    errs, warns, changed = [], [], {}
    for ip in imgs:
        jf = REV / f"{ip.stem}.json"
        if not jf.exists():
            errs.append(f"{ip.name}: no reviewed json"); continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        with Image.open(ip) as im:
            W, H = im.size
        if d["imagePath"] != ip.name or (d["imageWidth"], d["imageHeight"]) != (W, H):
            errs.append(f"{ip.name}: json imagePath/size {d['imagePath']} {d['imageWidth']}x{d['imageHeight']} vs {W}x{H}")
            continue
        new = []
        for k, s in enumerate(d["shapes"]):
            if s["label"] not in LABEL_MAP or s["shape_type"] != "oriented_rectangle" or len(s["points"]) != 4:
                errs.append(f"{ip.name}: bad shape {k + 1}: {s['label']} {s['shape_type']} {len(s['points'])} pts"); continue
            new.append((LABEL_MAP[s["label"]], [(float(x), float(y)) for x, y in s["points"]]))
        old = [(int(r[0]), [(float(r[1 + 2 * i]) * W, float(r[2 + 2 * i]) * H) for i in range(4)])
               for r in read_txt(DST / "labels_obb" / SP / f"{ip.stem}.txt")]
        same = len(old) == len(new) and all(
            co == cn and all(abs(a - b) <= 0.011 for po, pn in zip(ps_o, ps_n) for a, b in zip(po, pn))
            for (co, ps_o), (cn, ps_n) in zip(old, new))
        if same:
            continue
        for k, (c, pts) in enumerate(new):
            out = sum(x < 0 or x > W or y < 0 or y > H for x, y in pts)
            if out:
                warns.append(f"{ip.name}: box {k + 1} has {out} corner(s) outside the image, clipped")
            if min(side_lengths(pts)) < 2:
                warns.append(f"{ip.name}: box {k + 1} ({CLASSES[c]}) is thinner than 2 px")
        if not new:
            warns.append(f"{ip.name}: no boxes left, kept as a background image (empty label file)")
        changed[ip.name] = dict(stem=ip.stem, W=W, H=H, old=old, new=new)
    extra = sorted({p.stem for p in REV.glob("*.json")} - {p.stem for p in imgs})
    if extra:
        errs.append(f"reviewed json without a {SP} image: {extra}")

    cnt_old, cnt_new = Counter(), Counter()
    for name, it in changed.items():
        co, cn = Counter(c for c, _ in it["old"]), Counter(c for c, _ in it["new"])
        cnt_old.update(co); cnt_new.update(cn)
        cls = "" if co == cn else "  " + ", ".join(f"{CLASSES[c]} {co[c]}->{cn[c]}" for c in range(3) if co[c] != cn[c])
        print(f"  {it['stem']:26s} {len(it['old'])} -> {len(it['new'])} boxes{cls}")
    print(f"changed images: {len(changed)}  boxes {sum(cnt_old.values())} -> {sum(cnt_new.values())}")
    print("warnings:", len(warns)); [print("  ", w) for w in warns]
    print("errors:", len(errs)); [print("  ", e) for e in errs]
    if errs:
        raise SystemExit("not applied: fix the errors first")
    if not APPLY:
        print("dry run; rerun with --apply to write"); return
    if not changed:
        print("nothing to do"); return
    if BAK.exists():
        raise SystemExit(f"{BAK} exists; remove it first")

    before = {sp: count(sp) for sp in SPLITS}
    BAK.mkdir()
    for sub in ("labels", "labels_obb"):
        shutil.copytree(DST / sub / SP, BAK / sub / SP)
    shutil.copytree(DST / "annotations", BAK / "annotations")
    for fn in ("file_mapping.csv", "README.md"):
        shutil.copy2(DST / fn, BAK / fn)

    cj = DST / "annotations" / f"instances_{SP}.json"
    coco = json.loads(cj.read_text(encoding="utf-8"))
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    next_id = max(a["id"] for a in coco["annotations"]) + 1
    for im in coco["images"]:
        it = changed.get(im["file_name"])
        if it is None:
            continue
        W, H = it["W"], it["H"]
        if (im["width"], im["height"]) != (W, H):
            raise SystemExit(f"COCO size mismatch for {im['file_name']}")
        old_ids = [a["id"] for a in by_img.get(im["id"], [])]
        yolo, obb, anns = [], [], []
        for k, (c, pts) in enumerate(it["new"]):
            pts = [(clip(x, W), clip(y, H)) for x, y in pts]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            yolo.append(f"{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
            obb.append(f"{c} " + " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in pts))
            if k < len(old_ids):
                aid = old_ids[k]
            else:
                aid, next_id = next_id, next_id + 1
            anns.append(dict(id=aid, image_id=im["id"], category_id=c, iscrowd=0,
                             bbox=[round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                             area=round((x1 - x0) * (y1 - y0), 2),
                             segmentation=[[round(v, 2) for p in pts for v in p]]))
        by_img[im["id"]] = anns
        txt = lambda rows: "\n".join(rows) + "\n" if rows else ""
        (DST / "labels" / SP / f"{it['stem']}.txt").write_text(txt(yolo))
        (DST / "labels_obb" / SP / f"{it['stem']}.txt").write_text(txt(obb))
    coco["annotations"] = [a for im in coco["images"] for a in by_img.get(im["id"], [])]
    cj.write_text(json.dumps(coco, ensure_ascii=False))

    # num_boxes in file_mapping.csv, edited line by line to keep every other byte (CRLF endings) as is
    fm = DST / "file_mapping.csv"
    with open(fm, encoding="utf-8", newline="") as f:  # newline="": keep \r\n as is
        lines, n_fm = f.read().splitlines(keepends=True), 0
    for i, ln in enumerate(lines):
        f = ln.split(",", 2)
        if len(f) > 2 and f[0] in changed and f[1] == SP:
            body, end = ln.rstrip("\r\n"), ln[len(ln.rstrip("\r\n")):]
            lines[i] = body.rsplit(",", 1)[0] + f",{len(changed[f[0]]['new'])}" + end
            n_fm += 1
    if n_fm != len(changed):
        raise SystemExit(f"file_mapping.csv: updated {n_fm} rows, expected {len(changed)} (backup in {BAK})")
    with open(fm, "w", encoding="utf-8", newline="") as f:
        f.write("".join(lines))

    for sub in ("labels", "labels_obb"):
        for c in (DST / sub).glob("*.cache"):
            c.unlink()

    after = {sp: count(sp) for sp in SPLITS}
    tot = lambda dd, k: sum(dd[sp][0][k] for sp in SPLITS)
    rows = ["| id | class | " + " | ".join(SPLITS) + " | total |", "|---|---|" + "---|" * len(SPLITS) + "---|"]
    for i, n in enumerate(CLASSES):
        rows.append(f"| {i} | {n} | " + " | ".join(str(after[sp][0][i]) for sp in SPLITS) + f" | {tot(after, i)} |")
    rows.append("| | images | " + " | ".join(str(after[sp][1]) for sp in SPLITS) + f" | {sum(after[sp][1] for sp in SPLITS)} |")
    readme = (DST / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"\| id \| class \|.*?\n\| \| images \|[^\n]*\n", "\n".join(rows) + "\n", readme, flags=re.S)
    empty = sorted(n for n, it in changed.items() if not it["new"])
    readme += (
        f"\n## {SP.capitalize()}-set LabelMe review ({date.today().isoformat()})\n\n"
        f"All {SP} images were checked by hand in LabelMe (`../{REV.name}/`); boxes were "
        f"moved, resized, relabelled, added or deleted where needed, and the {SP} labels, OBB labels, COCO json and "
        f"`num_boxes` in `file_mapping.csv` were aligned to it by `../sync_train_labelme_check.py"
        f"{' --val' if SP == 'val' else ''}`. Other splits are unchanged. Pre-review annotations are backed up in "
        f"`../{BAK.name}/`.\n\n"
        f"- images changed: {len(changed)}; {SP} boxes {sum(before[SP][0].values())} → {sum(after[SP][0].values())}\n"
        + "".join(f"- {CLASSES[c]}: {before[SP][0][c]} → {after[SP][0][c]}\n" for c in range(3))
        + f"- {SP} images with >= 2 classes: {before[SP][2]} → {after[SP][2]}\n"
        + (f"- no defect left (kept as background images, empty label file): {', '.join(empty)}\n" if empty else ""))
    (DST / "README.md").write_text(readme, encoding="utf-8")
    print(SP, "before", dict(before[SP][0]), before[SP][1], "-> after", dict(after[SP][0]), after[SP][1],
          f"multi-class {before[SP][2]} -> {after[SP][2]}; backup in {BAK}")


if __name__ == "__main__":
    main()
