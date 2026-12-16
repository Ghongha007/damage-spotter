"""damage-spotter on the command line: the browser page's model and maths, with what a browser tab can't do: no size
limit, every processor core, GeoTIFFs with map coordinates, several after images or a whole folder of pairs at once,
a comparison of scan sizes, and a check that the two images line up.
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__, align, core, images, model

IMG = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")


def log(*a, quiet=False):
    if not quiet:
        print(*a, file=sys.stderr, flush=True)


# ---- finding the pairs --------------------------------------------------------------------------------------------
def pairs_in(folder):
    """Pairs in a folder by name: the same name with pre/before and post/after, e.g. palu_pre.jpg + palu_post.jpg."""
    tok = re.compile(r"(?<![a-z0-9])(pre|before|post|after)(?![a-z0-9])", re.I)
    groups = {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in IMG:
            continue
        m = list(tok.finditer(p.stem))
        if not m:
            continue
        t = m[-1]
        key = (p.stem[:t.start()] + "*" + p.stem[t.end():]).lower()
        side = "pre" if t.group(1).lower() in ("pre", "before") else "post"
        groups.setdefault(key, {}).setdefault(side, []).append(str(p))
    out = []
    for key, g in groups.items():
        if g.get("pre") and g.get("post"):
            out.append((g["pre"][0], g["post"], None))
        else:
            log(f"  no partner for {key.replace('*', '(pre|post)')}: skipped")
    return out


def pairs_from_csv(f):
    out = []
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items()}
            pre, post = r.get("before") or r.get("pre"), r.get("after") or r.get("post")
            if pre and post:
                out.append((pre, [post], float(r["mpp"]) if r.get("mpp") else None))
    return out


# ---- outputs -------------------------------------------------------------------------------------------------------
def _font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def overlay_png(post, cls, path, alpha=0.55):
    o = post.astype(np.float32)
    m = cls > 0
    pal = np.array([c or (0, 0, 0) for c in core.COLOURS], np.float32)
    o[m] = (1 - alpha) * o[m] + alpha * pal[cls[m]]
    im = Image.fromarray(o.astype(np.uint8))
    k = min(1.0, 8000 / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    W, H = im.size
    band = max(22, round(W / 45))
    c = Image.new("RGB", (W, H + band), (17, 17, 17))
    c.paste(im, (0, 0))
    d, f = ImageDraw.Draw(c), _font(round(band * 0.5))
    x, y = band * 0.4, H + band * 0.25
    for n, col in zip(core.CLASSES[1:], core.COLOURS[1:]):
        d.rectangle((x, y + band * 0.05, x + band * 0.4, y + band * 0.45), fill=col)
        x += band * 0.55
        d.text((x, y), n, font=f, fill=(229, 231, 235))
        x += d.textlength(n, font=f) + band * 0.6
    d.text((x, y), "· damage-spotter by OSINT JOURNO: AI model leads, not a damage assessment.", font=f, fill=(229, 231, 235))
    c.save(path)


def write_csv(rows, path):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_geojson(rows, path, meta):
    feats = [dict(type="Feature", geometry=dict(type="Point", coordinates=[r["lon"], r["lat"]]),
                  properties={k: v for k, v in r.items() if k not in ("lon", "lat")}) for r in rows]
    Path(path).write_text(json.dumps(dict(type="FeatureCollection", name=meta, features=feats), indent=1))


# ---- one scan ------------------------------------------------------------------------------------------------------
def run_one(sess, pre_path, post_path, args, size, out, stem, mpp=None):
    t0 = time.time()
    P = images.load(pre_path, post_path, mpp=mpp or args.mpp, size=size, max_side=args.max_side, bbox=args.bbox)
    for n in P.notes:
        log("  " + n, quiet=args.quiet)
    work_mpp = (P.mpp / P.scale) if P.mpp else None
    shifted = None
    if args.align:
        dx, dy, s = align.global_shift(P.pre, P.post)
        if s >= 3.5 and (dx or dy):
            P.post = align.shift(P.post, dx, dy)
            shifted = [int(dx), int(dy)]
            log(f"  Moved the after image by {dx}, {dy} px to line it up (clarity {s:.1f}).", quiet=args.quiet)
        else:
            log("  --align: found no clear shift; left the after image as it was.", quiet=args.quiet)
    chk = None if args.no_check else align.check(P.pre, P.post, work_mpp)
    if chk:
        msg = (f"  Alignment: {chk['verdict']}" + (f", typical shift {chk['median_px']} px" if chk.get("median_px") is not None else "")
               + (f" ({chk['median_m']} m)" if chk.get("median_m") is not None else "")
               + (f", worst tenth {chk['p90_px']} px" if chk.get("p90_px") is not None else "")
               + f" ({chk['measured']} of {chk['windows']} areas measured).")
        log(msg, quiet=args.quiet)
        if chk["verdict"] == "not lined up" and not args.align:
            log("  The images don't line up, so standing buildings may be marked destroyed. Try --align, or crop the "
                "images to the same place; in hills, images from different angles may not line up anywhere.", quiet=args.quiet)
    nT = len(core.tiles(P.pre.shape[1], P.pre.shape[0]))
    prog = (lambda i, n: print(f"\r  part {i} of {n}", end="", file=sys.stderr, flush=True)) if not args.quiet and nT > 1 else None
    cls, conf = core.scan(sess, P.pre, P.post, prog)
    if prog:
        print(file=sys.stderr)
    lst, _ = core.buildings(cls, conf, args.min_px)
    shares, n = core.area_shares(cls), core.counts(lst)
    rows = core.records(lst, P.W, P.H, P.scale, P.mpp, P.to_lonlat)
    secs = round(time.time() - t0, 1)

    files = {}
    if not args.no_files:
        out.mkdir(parents=True, exist_ok=True)
        files["png"] = str(out / f"{stem}.png")
        overlay_png(P.post, cls, files["png"])
        files["csv"] = str(out / f"{stem}.csv")
        write_csv(rows, files["csv"])
        if P.to_lonlat:
            files["geojson"] = str(out / f"{stem}.geojson")
            write_geojson(rows, files["geojson"], stem)
        files["json"] = str(out / f"{stem}.json")
    res = dict(tool=f"damage-spotter {__version__} (OSINT JOURNO), command line", model=model.URL, model_licence=model.LICENCE,
               made=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               before_image=str(pre_path), after_image=str(post_path), image_size_px=[P.W, P.H],
               scan_size_px=[int(P.pre.shape[1]), int(P.pre.shape[0])], scan_size_setting=size,
               resolution_m_per_px=round(P.mpp, 3) if P.mpp else None, resized_by=round(P.scale, 4),
               scanned_m_per_px=round(work_mpp, 3) if work_mpp else None, seconds=secs, after_image_shifted_px=shifted,
               alignment={k: v for k, v in (chk or {}).items() if k != "shifts"} or None,
               building_area_share={c.lower(): round(v, 3) for c, v in zip(core.CLASSES[1:], shares)},
               building_patches={c.lower(): v for c, v in zip(core.CLASSES[1:], n)},
               note=core.NOTE, files=files, buildings=rows)
    if files:
        Path(files["json"]).write_text(json.dumps(res, indent=2))
    return res, cls


def agreement(maps):
    """How much scans at different sizes agree, on the smallest scan's grid: building overlap (IoU) and, where both
    see a building, how often they give the same level. The lowest pair is reported."""
    h, w = min(m.shape for m in maps)
    rs = [np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST)) if m.shape != (h, w) else m for m in maps]
    worst = None
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i] > 0, rs[j] > 0
            union = (a | b).sum()
            both = a & b
            iou = both.sum() / union if union else 1.0
            same = (rs[i][both] == rs[j][both]).mean() if both.any() else 1.0
            if worst is None or iou + same < worst[0] + worst[1]:
                worst = (float(iou), float(same))
    return dict(building_overlap=round(worst[0], 2), same_level_where_both_see_a_building=round(worst[1], 2))


def stem_for(post, size, multi_size, used):
    s = Path(str(post).split("?")[0]).stem + ("" if not multi_size else f"-{size}")
    base, k = s, 2
    while s in used:
        s, k = f"{base}-{k}", k + 1
    used.add(s)
    return s


def fmt(res):
    sh = res["building_area_share"]
    a = res.get("alignment") or {}
    return (f"no damage {sh['no damage']:.0%}, minor {sh['minor damage']:.0%}, major {sh['major damage']:.0%}, "
            f"destroyed {sh['destroyed']:.0%} of building area; {sum(res['building_patches'].values())} patches; "
            f"{res['seconds']} s" + (f"; alignment: {a['verdict']}" if a else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="damage-spotter",
        description="Colour each building by likely damage in before/after satellite images of a natural disaster. "
                    "A lead to check, not a damage assessment; natural disasters only, never conflict.",
        epilog="Examples:\n"
               "  damage-spotter before.jpg after.jpg\n"
               "  damage-spotter before.tif after-day2.tif after-day9.tif          several after images, one before\n"
               "  damage-spotter before.jpg after.jpg --sizes 1024,2048,4096     compare scan sizes\n"
               "  damage-spotter --batch folder/                                  pairs named *_pre / *_post (or before/after)\n"
               "  damage-spotter https://.../pre-visual.tif https://.../post-visual.tif --bbox=-118.15,34.17,-118.12,34.19\n"
               "Model: CC BY-NC-SA 4.0, non-commercial use only. Images stay on this computer.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="the before image, then one or more after images (files or https:// GeoTIFF links)")
    ap.add_argument("--batch", metavar="FOLDER", help="scan every pre/post (or before/after) pair in a folder")
    ap.add_argument("--pairs", metavar="CSV", help="scan the pairs in a CSV with columns before, after (and optionally mpp)")
    ap.add_argument("--out", default="damage-spotter-out", help="folder for the results (default: %(default)s)")
    ap.add_argument("--mpp", type=float, help="metres per pixel of the images (read from GeoTIFFs automatically)")
    ap.add_argument("--size", default="auto", help="scan size: auto (use the resolution) or the longest side in pixels, e.g. 2048")
    ap.add_argument("--sizes", help="scan at several sizes and compare, e.g. 1024,2048,4096 (enlarged press images: try small ones)")
    ap.add_argument("--max-side", type=int, default=0, help="shrink anything bigger than this many pixels (default: no limit)")
    ap.add_argument("--bbox", help="only this area of two GeoTIFFs: west,south,east,north in degrees; write it with = (--bbox=-118.15,34.17,...) when it starts with a minus")
    ap.add_argument("--align", action="store_true", help="move the after image to line up with the before image first")
    ap.add_argument("--no-check", action="store_true", help="skip the alignment check")
    ap.add_argument("--min-px", type=int, default=20, help="smallest building patch kept, in scanned pixels (default: %(default)s)")
    ap.add_argument("--threads", type=int, default=0, help="processor threads (default: all)")
    ap.add_argument("--model", help="a local copy of damage_int8.onnx (default: downloaded once from Hugging Face)")
    ap.add_argument("--no-files", action="store_true", help="print the summary only; write no result files")
    ap.add_argument("--json", action="store_true", help="print the full results as JSON on standard output")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"damage-spotter {__version__}")
    args = ap.parse_args(argv)

    if args.bbox:
        try:
            args.bbox = tuple(float(v) for v in args.bbox.split(","))
            assert len(args.bbox) == 4
        except (ValueError, AssertionError):
            ap.error("--bbox takes west,south,east,north in degrees, e.g. --bbox=-118.15,34.17,-118.12,34.19")
    sizes = [s.strip() for s in args.sizes.split(",")] if args.sizes else [args.size]
    for s in sizes:
        if s != "auto" and not s.isdigit():
            ap.error(f"scan sizes are 'auto' or a number of pixels, not {s!r}")
    sizes = [s if s == "auto" else int(s) for s in sizes]

    jobs = []
    if args.batch:
        jobs += pairs_in(args.batch)
    if args.pairs:
        jobs += pairs_from_csv(args.pairs)
    if args.images:
        if len(args.images) < 2:
            ap.error("give a before image and at least one after image")
        jobs.append((args.images[0], args.images[1:], None))
    if not jobs:
        ap.error("nothing to scan: give two images, --batch FOLDER or --pairs CSV")
    for pre, posts, _ in jobs:
        for p in [pre, *posts]:
            if not str(p).startswith(("http://", "https://")) and not os.path.exists(p):
                ap.error(f"no such file: {p}")

    sess = model.session(args.model, args.threads, args.quiet)
    out, used, results = Path(args.out), set(), []
    for pre, posts, mpp in jobs:
        for post in posts:
            maps = []
            for size in sizes:
                stem = stem_for(post, size, len(sizes) > 1, used)
                log(f"{Path(str(pre)).name} -> {Path(str(post)).name}" + (f" at scan size {size}" if len(sizes) > 1 or size != "auto" else ""), quiet=args.quiet)
                res, cls = run_one(sess, pre, post, args, size, out, stem, mpp)
                log("  " + fmt(res), quiet=args.quiet)
                results.append(res)
                maps.append(cls)
            if len(maps) > 1:
                ag = agreement(maps)
                for r in results[-len(maps):]:
                    r["size_agreement"] = ag
                log(f"  Scan sizes compared: building overlap {ag['building_overlap']:.0%}, same level where both see a "
                    f"building {ag['same_level_where_both_see_a_building']:.0%}." +
                    (" They disagree a lot: treat this pair's result with extra care." if min(ag.values()) < 0.6 else ""), quiet=args.quiet)

    if not args.no_files:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["before", "after", "scan_size", "scan_px", "scanned_m_per_px", "seconds", "alignment", "typical_shift_m",
                        "no_damage_share", "minor_share", "major_share", "destroyed_share", "patches", "files"])
            for r in results:
                a, sh = r.get("alignment") or {}, r["building_area_share"]
                w.writerow([r["before_image"], r["after_image"], r["scan_size_setting"], "x".join(map(str, r["scan_size_px"])),
                            r["scanned_m_per_px"] or "", r["seconds"], a.get("verdict", ""), a.get("median_m", "") or "",
                            sh["no damage"], sh["minor damage"], sh["major damage"], sh["destroyed"],
                            sum(r["building_patches"].values()), r["files"].get("json", "")])
        log(f"Results in {out}/ (summary.csv, and a .png, .csv, .json per scan; .geojson for GeoTIFFs).", quiet=args.quiet)
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
