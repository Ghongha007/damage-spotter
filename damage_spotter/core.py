"""The maths around the model, the same as damage.js in the browser page: tiles, stitching, buildings, shares, records.

Kept in step with damage.js so the command line and the page give the same answer for the same image at the same
working size.
"""
import math

import numpy as np

TILE, OVERLAP = 1024, 128     # xBD images are 1024 px; bigger images are cut into overlapping tiles
TRAIN_MPP = 0.5               # xBD imagery is about 0.5 m per pixel (Gupta et al., CVPR Workshops 2019)
CLASSES = ["Background", "No damage", "Minor damage", "Major damage", "Destroyed"]
COLOURS = [None, (0x22, 0xC5, 0x5E), (0xFA, 0xCC, 0x15), (0xF9, 0x73, 0x16), (0xEF, 0x44, 0x44)]
NOTE = ("AI model leads, not a damage assessment. Trained on natural disasters only (xBD), never conflict. Minor and "
        "major damage are the least reliable levels. A building here is a connected patch of building pixels; in dense "
        "areas touching buildings merge, so patch counts undercount there. Use the area shares. Confirm every building "
        "in the images and from other sources.")


def ceil32(n):
    return max(32, math.ceil(n / 32) * 32)


def scale_for(mpp):
    """How much to resize an image so it reaches the model at about 0.5 m per pixel. 1 without a resolution."""
    if not mpp or mpp <= 0 or not math.isfinite(mpp):
        return 1.0
    return max(0.25, min(4.0, mpp / TRAIN_MPP))


def work_scale(W, H, mpp=None, size="auto", max_side=None):
    """The working scale. size "auto" uses the resolution if given; a number makes the longest side that many pixels.
    max_side (None: no limit, unlike the page's 4,096) shrinks anything bigger. Returns (scale, shrunk)."""
    L = max(W, H)
    s = scale_for(mpp) if size in (None, "auto") else min(2.0, float(size) / L)
    shrunk = bool(max_side and L * s > max_side)
    if shrunk:
        s = max_side / L
    return s, shrunk


def positions(N, size=TILE, overlap=OVERLAP):
    """Tile start positions along one axis: every size - overlap, the last one pinned to the edge."""
    if N <= size:
        return [0]
    out, p = [], 0
    while p + size < N:
        out.append(p)
        p += size - overlap
    if out[-1] != N - size:
        out.append(N - size)
    return out


def bounds(ps, N, size=TILE):
    """Where each tile's result is written: from the middle of its overlap with the tile before to the middle of its
    overlap with the tile after, so every pixel is written exactly once, by the tile that sees most around it."""
    return [(0 if i == 0 else -(-(ps[i - 1] + size + p) // 2), N if i == len(ps) - 1 else -(-(p + size + ps[i + 1]) // 2))
            for i, p in enumerate(ps)]


def tiles(W, H, size=TILE):
    xs, ys = positions(W, size), positions(H, size)
    bx, by = bounds(xs, W, size), bounds(ys, H, size)
    w, h = min(size, W), min(size, H)
    return [dict(x=x, y=y, w=w, h=h, pw=ceil32(w), ph=ceil32(h), wx0=bx[i][0], wx1=bx[i][1], wy0=by[j][0], wy1=by[j][1])
            for j, y in enumerate(ys) for i, x in enumerate(xs)]


def scan(session, pre, post, progress=None):
    """pre, post: uint8 arrays H x W x 3 at the working size. Returns the class map (0 background, 1-4 damage) and the
    confidence map (the chosen class's softmax probability, 0-255), both H x W uint8."""
    H, W = pre.shape[:2]
    cls = np.zeros((H, W), np.uint8)
    conf = np.zeros((H, W), np.uint8)
    T = tiles(W, H)

    def tensor(a, t):
        c = np.zeros((t["ph"], t["pw"], 3), np.float32)      # padded with black, as in the page
        c[:t["h"], :t["w"]] = a[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]] / 255.0
        return c.transpose(2, 0, 1)[None]

    for k, t in enumerate(T):
        lo = session.run(None, {"pre": tensor(pre, t), "post": tensor(post, t)})[0][0]
        y0, y1, x0, x1 = t["wy0"] - t["y"], t["wy1"] - t["y"], t["wx0"] - t["x"], t["wx1"] - t["x"]
        lo = lo[:, y0:y1, x0:x1]
        best = lo.argmax(0)
        bv = lo.max(0)
        p = 1.0 / np.exp(lo - bv).sum(0)
        cls[t["wy0"]:t["wy1"], t["wx0"]:t["wx1"]] = best
        conf[t["wy0"]:t["wy1"], t["wx0"]:t["wx1"]] = np.round(255 * p)
        if progress:
            progress(k + 1, len(T))
    return cls, conf


def buildings(cls, conf, min_px=20):
    """Connected groups of building pixels (4-neighbours). Each gets the damage level most of its pixels have (ties go
    to the worse level), that level's share, its mean confidence, area, box and centre. Groups under min_px dropped."""
    from scipy import ndimage
    lab, n = ndimage.label(cls > 0)          # the default structure is the 4-neighbour cross
    if n == 0:
        return [], lab
    idx = lab.ravel()
    c = cls.ravel().astype(np.int64)
    counts = np.zeros((n + 1, 5), np.int64)
    np.add.at(counts, (idx, c), 1)
    csum = np.zeros((n + 1, 5), np.float64)
    np.add.at(csum, (idx, c), conf.ravel())
    objs = ndimage.find_objects(lab)
    ys, xs = np.indices(cls.shape)
    sx = np.bincount(idx, xs.ravel(), n + 1)
    sy = np.bincount(idx, ys.ravel(), n + 1)
    out = []
    for i in range(1, n + 1):
        cnt = counts[i]
        area = int(cnt[1:].sum())
        if area < min_px:
            continue
        best = max(range(1, 5), key=lambda k: (cnt[k], k))
        sl = objs[i - 1]
        out.append(dict(id=i, c=best, share=cnt[best] / area, conf=csum[i, best] / cnt[best] / 255, area=area,
                        x1=sl[1].start, y1=sl[0].start, x2=sl[1].stop, y2=sl[0].stop,
                        cx=sx[i] / area + 0.5, cy=sy[i] / area + 0.5, mix=[v / area for v in cnt[1:]]))
    return out, lab


def counts(lst):
    return [sum(1 for b in lst if b["c"] == c) for c in (1, 2, 3, 4)]


def area_shares(cls):
    """Share of all building pixels at each damage level (1-4)."""
    n = np.bincount(cls.ravel(), minlength=5)
    b = n[1:].sum()
    return [float(n[c] / b) if b else 0.0 for c in (1, 2, 3, 4)]


def records(lst, W, H, scale, mpp, transform=None):
    """One plain record per building, in the original image's pixels. mpp: metres per original pixel (0 if unknown).
    transform(x, y) -> (lon, lat) for an original pixel, for georeferenced images."""
    k = 1 / scale
    m2 = (mpp * k) ** 2 if mpp and mpp > 0 else 0
    out = []
    for i, b in enumerate(lst):
        r = dict(number=i + 1, damage=CLASSES[b["c"]], share_of_pixels=round(b["share"], 2), confidence=round(b["conf"], 2),
                 area_px=round(b["area"] * k * k), area_m2=round(b["area"] * m2) if m2 else "",
                 x1=round(b["x1"] * k), y1=round(b["y1"] * k), x2=round(b["x2"] * k), y2=round(b["y2"] * k),
                 centre_x_pct=round(b["cx"] * k / W * 100, 1), centre_y_pct=round(b["cy"] * k / H * 100, 1))
        if transform:
            lon, lat = transform(b["cx"] * k, b["cy"] * k)
            r["lon"], r["lat"] = round(lon, 7), round(lat, 7)
        out.append(r)
    return out
