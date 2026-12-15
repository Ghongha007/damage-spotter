# xBD damage model: make the 8-bit browser version and check it scores like the original (Kaggle notebook, CPU is enough).
# Inputs (right panel -> Add Input): the dataset qianlanzz/xbd-dataset, and Your Work -> xbd-train (its finished run).
# Output: damage_int8.onnx (the file the browser tool will load), int8_check.json, and examples/ (before/after pairs
# with the most damage, from different disasters, for the tool's examples).
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "shapely"], check=True)

import glob, json, os, random, time
import numpy as np
from PIL import Image, ImageDraw
from shapely import wkt as shapely_wkt
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

N_PAIRS = 150          # test pairs scored with both models (seeded, so the same pairs every time)
OUT = "/kaggle/working"
CLASSES = ["background", "no damage", "minor damage", "major damage", "destroyed"]
SUBTYPE = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4, "un-classified": 255}

# ---------- 1. the trained model and the 8-bit version ----------
fp32 = sorted(glob.glob("/kaggle/input/**/best_model/damage_fp32.onnx", recursive=True))
assert fp32, "damage_fp32.onnx not found: add Your Work -> xbd-train (the finished run) as an input."
fp32 = fp32[-1]; print("model:", fp32)
opt = os.path.join(OUT, "damage_fp32_opt.onnx"); int8 = os.path.join(OUT, "damage_int8.onnx")
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.optimized_model_filepath = opt
ort.InferenceSession(fp32, so, providers=["CPUExecutionProvider"])     # folds constants so the weights can be quantised
quantize_dynamic(opt, int8, weight_type=QuantType.QUInt8, op_types_to_quantize=["Conv"])
os.remove(opt)
print(f"fp32 {os.path.getsize(fp32) / 1e6:.1f} MB -> int8 {os.path.getsize(int8) / 1e6:.1f} MB")

def session(path):
    o = ort.SessionOptions(); o.intra_op_num_threads = 4
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
S = {"fp32": session(fp32), "int8": session(int8)}

# ---------- 2. test pairs and their labels ----------
pres = sorted(glob.glob("/kaggle/input/**/test/**/*_pre_disaster.png", recursive=True))
labels = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/test/**/*_post_disaster.json", recursive=True)}
# This copy of xBD also holds label masks saved as PNGs with the same names as the photos: keep only real colour photos
# (masks are one-channel). Training kept the first file of each name in sorted order, which is the photo.
def is_photo(path):
    with Image.open(path) as im: return im.mode == "RGB"
pairs, seen = [], set()
for pre in pres:
    name = os.path.basename(pre).replace("_pre_disaster.png", ""); post = pre.replace("_pre_disaster.png", "_post_disaster.png")
    lab = labels.get(name + "_post_disaster.json")
    if name in seen or not (os.path.exists(post) and lab and is_photo(pre) and is_photo(post)): continue
    seen.add(name); pairs.append({"name": name, "pre": pre, "post": post, "label": lab})
pairs.sort(key=lambda p: p["name"])
print("folders used:", sorted({os.path.dirname(p["pre"]) for p in pairs}))
print("test pairs found:", len(pairs), "(expected 933)")

def mask(p):
    js = json.load(open(p["label"])); m = Image.new("L", (1024, 1024), 0); d = ImageDraw.Draw(m); counts = [0] * 5
    for f in sorted(js["features"]["xy"], key=lambda f: SUBTYPE.get(f["properties"].get("subtype", "no-damage"), 1) % 255):
        v = SUBTYPE.get(f["properties"].get("subtype", "no-damage"), 1); g = shapely_wkt.loads(f["wkt"])
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if not poly.is_empty and len(poly.exterior.coords) >= 3: d.polygon([(x, y) for x, y in poly.exterior.coords], fill=v)
        if v != 255: counts[v] += 1
    return np.asarray(m), counts

def rgb(path): return (np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

# ---------- 3. score both models on the same pairs (the xView2 formula, as in training) ----------
def f1(t, p, n): return 2 * t / (2 * t + p + n) if (2 * t + p + n) > 0 else 0.0
acc = {k: {"loc": np.zeros(3), "tp": np.zeros(5), "fp": np.zeros(5), "fn": np.zeros(5)} for k in S}
same, total, secs = 0, 0, {k: 0.0 for k in S}
chosen = random.Random(0).sample(pairs, min(N_PAIRS, len(pairs)))
for i, p in enumerate(chosen):
    y, _ = mask(p); a, b = rgb(p["pre"]), rgb(p["post"]); preds = {}
    for k, s in S.items():
        t = time.time(); preds[k] = s.run(None, {"pre": a, "post": b})[0][0].argmax(0); secs[k] += time.time() - t
        valid = y != 255; gb = (y >= 1) & (y <= 4) & valid; pb = (preds[k] >= 1) & valid; A = acc[k]
        A["loc"] += [(gb & pb).sum(), (~gb & pb & valid).sum(), (gb & ~pb).sum()]
        for c in range(1, 5):
            g, q = gb & (y == c), gb & (preds[k] == c)
            A["tp"][c] += (g & q).sum(); A["fp"][c] += (~g & q).sum(); A["fn"][c] += (g & ~q).sum()
    same += (preds["fp32"] == preds["int8"]).sum(); total += y.size
    if i % 25 == 0: print(f"  {i}/{len(chosen)}")

result = {}
for k, A in acc.items():
    loc = f1(*A["loc"]); per = [f1(A["tp"][c], A["fp"][c], A["fn"][c]) for c in range(1, 5)]
    dmg = 4 / sum(1 / (x + 1e-6) for x in per)
    result[k] = {"score": 0.3 * loc + 0.7 * dmg, "loc_f1": loc, "dmg_f1": dmg, **{f"f1_{CLASSES[c].replace(' ', '_')}": per[c - 1] for c in range(1, 5)},
                 "sec_per_1024_pair_4_threads": secs[k] / len(chosen), "mb": os.path.getsize(fp32 if k == "fp32" else int8) / 1e6}
result["pairs"] = len(chosen); result["same_class_pixels_pct"] = 100 * same / total
json.dump(result, open(os.path.join(OUT, "int8_check.json"), "w"), indent=1)
print(json.dumps(result, indent=1))

# ---------- 4. example pairs for the tool: the most damaged pair from each of six disasters ----------
best = {}
for p in pairs:
    _, c = mask(p); hurt = c[3] + c[4] + 0.5 * c[2]
    disaster = p["name"].rsplit("_", 1)[0]
    if hurt > best.get(disaster, (0, None))[0]: best[disaster] = (hurt, p, c)
os.makedirs(os.path.join(OUT, "examples"), exist_ok=True); listed = []
for disaster, (hurt, p, c) in sorted(best.items(), key=lambda x: -x[1][0])[:6]:
    for side in ("pre", "post"):
        Image.open(p[side]).convert("RGB").save(os.path.join(OUT, "examples", f"{p['name']}_{side}.jpg"), quality=88)
    listed.append({"name": p["name"], "disaster": disaster, "buildings": dict(zip(CLASSES[1:], c[1:]))})
json.dump(listed, open(os.path.join(OUT, "examples", "examples.json"), "w"), indent=1)
print("examples:", [x["name"] for x in listed])
print("CHECK DONE")
