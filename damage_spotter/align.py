"""Do the before and after images line up? Measured by cross-correlation of edge maps (edges survive the colour
changes between two dates and two satellites better than raw pixels do). Numpy only.
"""
import numpy as np


def _gray(a):
    return a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _box(a, r):
    # box blur of radius r, by cumulative sums along each axis
    if r < 1:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def edges(a):
    g = _box(_gray(a), 1)
    gy, gx = np.gradient(g)
    return _box(np.hypot(gx, gy), 2)


def _xcorr(a, b, maxs):
    """Shift (dx, dy) that moves b onto a, searched within maxs pixels, and how clearly the best shift stands out
    (peak height in standard deviations of the search area; under 3.5 is a guess)."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    r = np.fft.ifft2(np.fft.fft2((a - a.mean()) * win) * np.conj(np.fft.fft2((b - b.mean()) * win))).real
    r = np.fft.fftshift(r)
    cy, cx = h // 2, w // 2
    sub = r[cy - maxs:cy + maxs + 1, cx - maxs:cx + maxs + 1]
    dy, dx = divmod(int(sub.argmax()), sub.shape[1])
    return dx - maxs, dy - maxs, float((sub.max() - sub.mean()) / (sub.std() + 1e-9))


def check(pre, post, mpp=None, win=512, step=256, maxs=48, min_clear=3.5):
    """Local misalignment across the image, at the working size, in overlapping windows. Windows where no shift stands
    out clearly (blank ground, or everything changed) are left out. Returns the median and 90th-percentile shift
    (pixels, and metres if mpp, the working metres per pixel, is known) and a verdict: "lined up", "check", "not
    lined up" or "unknown". Calibrated on xBD pairs (2 to 6 px apart at 0.5 m), the Eaton fire pair (about 6 px:
    roofs lean differently, and the model still did well), and pairs shifted on purpose."""
    ea, eb = edges(pre), edges(post)
    H, W = ea.shape
    win = min(win, H, W)
    maxs = min(maxs, win // 4)
    shifts = []
    for y in range(0, max(1, H - win + 1), step):
        for x in range(0, max(1, W - win + 1), step):
            a, b = ea[y:y + win, x:x + win], eb[y:y + win, x:x + win]
            if a.std() < 1e-3 or b.std() < 1e-3:
                continue
            dx, dy, z = _xcorr(a, b, maxs)
            shifts.append((x, y, dx, dy, z))
    good = [s for s in shifts if s[4] >= min_clear]
    if len(good) < 3:
        return dict(measured=len(good), windows=len(shifts), verdict="unknown",
                    note="Too few areas with shared detail to measure how well the images line up.")
    d = np.array([np.hypot(s[2], s[3]) for s in good])
    med, big = float(np.median(d)), float(np.percentile(d, 90))
    m = (lambda v: round(v * mpp, 1)) if mpp else (lambda v: None)
    px = med * mpp / 0.5 if mpp else med     # in pixels at the model's 0.5 m, where a house is about 20 px
    verdict = "lined up" if px <= 7 else "check" if px <= 10 else "not lined up"
    return dict(measured=len(good), windows=len(shifts), median_px=round(med, 1), p90_px=round(big, 1),
                median_m=m(med), p90_m=m(big), verdict=verdict,
                shifts=[dict(x=s[0], y=s[1], dx=int(s[2]), dy=int(s[3])) for s in good])


def global_shift(pre, post, max_side=1024):
    """One shift for the whole after image, measured on shrunk edge maps (up to a quarter of the image). Returns
    (dx, dy) in working pixels and how clearly it stands out (under 3.5 is a guess)."""
    H, W = pre.shape[:2]
    k = max(1, int(np.ceil(max(H, W) / max_side)))
    a, b = edges(pre[::k, ::k]), edges(post[::k, ::k])
    dx, dy, z = _xcorr(a, b, min(a.shape) // 4)
    return dx * k, dy * k, z


def shift(img, dx, dy):
    """Move an image by whole pixels, filling with black."""
    out = np.zeros_like(img)
    H, W = img.shape[:2]
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    w, h = W - abs(dx), H - abs(dy)
    if w > 0 and h > 0:
        out[yd:yd + h, xd:xd + w] = img[ys:ys + h, xs:xs + w]
    return out
