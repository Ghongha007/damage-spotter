# Real-world test: the browser model on the Eaton fire (Los Angeles, January 2025), scored against CAL FIRE's
# house-by-house damage inspections (DINS). Imagery: Maxar Open Data Program (CC BY-NC 4.0).
# Runs the model exactly as the page does: image scaled to 0.5 m per pixel, 1024-pixel tiles with 128 overlap,
# padded with black, each pixel written once by the tile that sees most around it.
import json, sys, os, time
os.environ.update(GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="8", GDAL_HTTP_RETRY_DELAY="3", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                  GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_CHUNK_SIZE="2097152", GDAL_CACHEMAX="256")
import collections, numpy as np, rasterio, onnxruntime as ort
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
MODEL = "/home/dippy/OSINT/damage-spotter/kaggle/run-v1/onnx/damage_int8.onnx"
items = {i["id"]: i for i in json.load(open(os.path.join(HERE, "la.json")))}
PRE, POST = "10400100A17E8600", "10400100A07CE400"          # WV03 1 Jan 2025 (24 deg off-nadir), WV03 14 Jan 2025 (10 deg)
X0, X1, Y0, Y1 = 393843.75, 396843.75, 3781843.75, 3783843.75  # 3 x 2 km over central Altadena, UTM 11N
MPP = 0.5; W, H = int((X1 - X0) / MPP), int((Y1 - Y0) / MPP)
TILE, OV = 1024, 128
t0 = time.time()

def read(cat):
    # the area spans two 5 km grid tiles: read each part and paste
    img = np.zeros((H, W, 3), np.uint8)
    for q in ("031311103032", "031311103033"):
        it = items[f"11/{q}/{cat}"]
        with rasterio.open(it["url"]) as r:
            b = r.bounds; ix0, ix1 = max(X0, b.left), min(X1, b.right)
            if ix1 <= ix0: continue
            c0, c1 = int(round((ix0 - X0) / MPP)), int(round((ix1 - X0) / MPP))
            for y1 in np.arange(Y1, Y0, -250.0):          # 250 m strips, top down, so progress shows
                y0 = max(Y0, y1 - 250); r0, r1 = int(round((Y1 - y1) / MPP)), int(round((Y1 - y0) / MPP))
                a = r.read(window=from_bounds(ix0, y0, ix1, y1, r.transform), out_shape=(3, r1 - r0, c1 - c0), resampling=Resampling.average)
                img[r0:r1, c0:c1] = a.transpose(1, 2, 0)
                print(f"  {cat} {q} strip to {Y1 - y0:.0f} m  {time.time()-t0:.0f}s", flush=True)
    return img

def positions(N):
    if N <= TILE: return [0]
    out, p = [], 0
    while p + TILE < N: out.append(p); p += TILE - OV
    if out[-1] != N - TILE: out.append(N - TILE)
    return out
def bounds(ps, N):
    return [(0 if i == 0 else -(-(ps[i-1] + TILE + p) // 2), N if i == len(ps) - 1 else -(-(p + TILE + ps[i+1]) // 2)) for i, p in enumerate(ps)]

cache = os.path.join(OUT, "pair.npz")
if os.path.exists(cache): z = np.load(cache); pre, post = z["pre"], z["post"]
else: pre, post = read(PRE), read(POST); np.savez(cache, pre=pre, post=post)
print("images", pre.shape, f"{time.time()-t0:.0f}s", flush=True)

so = ort.SessionOptions(); so.intra_op_num_threads = 4
s = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
cls = np.zeros((H, W), np.uint8)
xs, ys = positions(W), positions(H); bx, by = bounds(xs, W), bounds(ys, H)
for j, y in enumerate(ys):
    for i, x in enumerate(xs):
        t = lambda a: (a[y:y+TILE, x:x+TILE].astype(np.float32) / 255).transpose(2, 0, 1)[None]
        lo = s.run(None, {"pre": t(pre), "post": t(post)})[0][0].argmax(0).astype(np.uint8)
        (a0, a1), (b0, b1) = bx[i], by[j]
        cls[b0:b1, a0:a1] = lo[b0-y:b1-y, a0-x:a1-x]
    print(f"row {j+1}/{len(ys)} {time.time()-t0:.0f}s", flush=True)
np.save(os.path.join(OUT, "cls.npy"), cls)

# --- score against the inspections -------------------------------------------------------------------------------
R = 10   # look within 5 m (10 px) of each inspection point: roofs lean differently in the two images
LV = ["not found", "no damage", "minor", "major", "destroyed"]
yy, xx = np.mgrid[-R:R+1, -R:R+1]; disk = (yy**2 + xx**2) <= R*R
rows = []
for X, Y, dmg, typ in json.load(open(os.path.join(HERE, "dins.json"))):
    if not (X0 + 10 < X < X1 - 10 and Y0 + 10 < Y < Y1 - 10) or dmg == "Inaccessible": continue
    c, r = int((X - X0) / MPP), int((Y1 - Y) / MPP)
    patch = cls[r-R:r+R+1, c-R:c+R+1][disk]; b = patch[patch > 0]
    if b.size == 0: lvl = 0
    else:
        n = np.bincount(b, minlength=5); lvl = max(range(1, 5), key=lambda k: (n[k], k))
    rows.append((dmg, typ, lvl))
conf = collections.OrderedDict()
for d in ["No Damage", "Affected (1-9%)", "Minor (10-25%)", "Major (26-50%)", "Destroyed (>50%)"]:
    conf[d] = [sum(1 for x in rows if x[0] == d and x[2] == k) for k in range(5)]
res = dict(area_m=[X1-X0, Y1-Y0], utm11n=[X0, Y0, X1, Y1], pre=PRE, post=POST, points=len(rows), radius_m=R*MPP,
           model_levels=LV, confusion=conf)
# headline: destroyed vs no damage, among structures the model found
D = conf["Destroyed (>50%)"]; N = conf["No Damage"]
tp, fn_ = D[4] + D[3], D[1] + D[2]; fp, tn = N[4] + N[3], N[1] + N[2]
res["found_pct"] = {"destroyed": round(100*(sum(D)-D[0])/sum(D), 1), "no_damage": round(100*(sum(N)-N[0])/sum(N), 1)}
res["destroyed_vs_undamaged"] = dict(tp=tp, fn=fn_, fp=fp, tn=tn, recall=round(tp/(tp+fn_), 3), precision=round(tp/(tp+fp), 3),
                                     f1=round(2*tp/(2*tp+fn_+fp), 3), accuracy=round((tp+tn)/(tp+tn+fp+fn_), 3))
res["minutes"] = round((time.time()-t0)/60, 1)
json.dump(res, open(os.path.join(OUT, "eaton_result.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
