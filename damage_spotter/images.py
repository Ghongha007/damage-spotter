"""Reading a before/after pair at the working size: ordinary images (JPEG, PNG, ...) with Pillow, and georeferenced
GeoTIFFs (files or https:// links, such as Maxar's open data) with rasterio, which also puts the after image on the
before image's map grid and gives every pixel a longitude and latitude.
"""
import math
import os

import numpy as np
from PIL import Image

from . import core

Image.MAX_IMAGE_PIXELS = None   # satellite scenes are big on purpose


class Pair:
    """pre, post: uint8 H x W x 3 at the working size. W, H: the original size in pixels. scale: working / original.
    mpp: metres per original pixel (0 if unknown). to_lonlat(x, y): original pixel -> (lon, lat), or None."""

    def __init__(self, pre, post, W, H, scale, mpp, to_lonlat=None, notes=()):
        self.pre, self.post, self.W, self.H, self.scale, self.mpp = pre, post, W, H, scale, mpp
        self.to_lonlat, self.notes = to_lonlat, list(notes)


def _is_raster(p):
    return str(p).lower().split("?")[0].endswith((".tif", ".tiff"))


def _rasterio():
    try:
        import rasterio  # noqa: F401
        return True
    except ImportError:
        return False


def load(pre_path, post_path, mpp=None, size="auto", max_side=None, bbox=None):
    if _is_raster(pre_path) and _is_raster(post_path) and _rasterio():
        geo = _load_geo(pre_path, post_path, mpp, size, max_side, bbox)
        if geo:
            return geo
    if bbox:
        raise SystemExit("--bbox needs two georeferenced GeoTIFFs (and rasterio: pip install 'damage-spotter[geo]').")
    return _load_plain(pre_path, post_path, mpp, size, max_side)


def _load_plain(pre_path, post_path, mpp, size, max_side):
    a = Image.open(pre_path).convert("RGB")
    b = Image.open(post_path).convert("RGB")
    W, H = a.size
    notes = []
    if b.size != a.size:
        ra, rb = W / H, b.size[0] / b.size[1]
        if abs(ra / rb - 1) > 0.02:
            notes.append(f"The after image has a different shape ({b.size[0]} x {b.size[1]}): it was stretched to the "
                         "before image's, so check both show the same area.")
        else:
            notes.append(f"The after image ({b.size[0]} x {b.size[1]}) was resized to the before image's size.")
    s, shrunk = core.work_scale(W, H, mpp, size, max_side)
    Ww, Hw = max(1, round(W * s)), max(1, round(H * s))
    if shrunk:
        notes.append(f"Shrunk to {Ww} x {Hw} to stay under {max_side} px.")
    pre = np.asarray(a.resize((Ww, Hw), Image.LANCZOS) if (Ww, Hw) != a.size else a)
    post = np.asarray(b.resize((Ww, Hw), Image.LANCZOS) if (Ww, Hw) != b.size else b)
    return Pair(pre, post, W, H, s, mpp or 0, None, notes)


def _load_geo(pre_path, post_path, mpp, size, max_side, bbox):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform as warp_xy, transform_bounds
    from rasterio.windows import from_bounds

    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "8")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
    os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
    os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
    with rasterio.open(pre_path) as A, rasterio.open(post_path) as B:
        if not A.crs or not B.crs:
            return None
        crs = A.crs
        bb = transform_bounds(B.crs, crs, *B.bounds) if B.crs != crs else tuple(B.bounds)
        x0, y0, x1, y1 = max(A.bounds.left, bb[0]), max(A.bounds.bottom, bb[1]), min(A.bounds.right, bb[2]), min(A.bounds.top, bb[3])
        if bbox:
            cb = transform_bounds("EPSG:4326", crs, *bbox)
            x0, y0, x1, y1 = max(x0, cb[0]), max(y0, cb[1]), min(x1, cb[2]), min(y1, cb[3])
        if x1 <= x0 or y1 <= y0:
            raise SystemExit("The two images (and the --bbox, if given) don't overlap.")
        res = abs(A.res[0])
        if crs.is_geographic:   # degrees: metres per pixel at the area's latitude
            lat = (y0 + y1) / 2
            native_mpp = res * 111320 * math.cos(math.radians(lat))
        else:
            native_mpp = res * (crs.linear_units_factor[1] if hasattr(crs, "linear_units_factor") else 1)
        mpp = mpp or native_mpp
        W, H = round((x1 - x0) / res), round((y1 - y0) / res)
        s, shrunk = core.work_scale(W, H, mpp, size, max_side)
        Ww, Hw = max(1, round(W * s)), max(1, round(H * s))
        notes = [f"Georeferenced: {W} x {H} px at {native_mpp:.2f} m per pixel, read at {Ww} x {Hw}"
                 f" ({native_mpp / s:.2f} m per pixel); the after image was put on the before image's map grid."]
        if shrunk:
            notes.append(f"Shrunk to stay under {max_side} px.")
        pre = A.read([1, 2, 3], window=from_bounds(x0, y0, x1, y1, A.transform), out_shape=(3, Hw, Ww),
                     resampling=Resampling.average)
        with WarpedVRT(B, crs=crs, resampling=Resampling.bilinear) as V:
            post = V.read([1, 2, 3], window=from_bounds(x0, y0, x1, y1, V.transform), out_shape=(3, Hw, Ww),
                          resampling=Resampling.average)

    def to_lonlat(x, y):
        lon, lat = warp_xy(crs, "EPSG:4326", [x0 + x * res], [y1 - y * res])
        return lon[0], lat[0]

    def fit(a):   # to 8-bit RGB: most open-data "visual" products already are
        a = a.transpose(1, 2, 0)
        if a.dtype != np.uint8:
            hi = np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1
            a = np.clip(a.astype(np.float32) / hi * 255, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(a)

    return Pair(fit(pre), fit(post), W, H, s, mpp, to_lonlat, notes)
