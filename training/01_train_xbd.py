# Step 1: train a building-damage model on xBD (before/after satellite images of 19 natural disasters).
# Kaggle settings (right panel): Accelerator = GPU T4 x2, Internet = ON (for pip and the ImageNet starting weights).
# Data: "Add Input" -> search "xbd-dataset" -> qianlanzz/xbd-dataset (34 GB, all four official splits with labels).
#
# FIRST do a quick test: leave DRY_RUN = True and click "Run All" (about 10 minutes). It checks the data, trains on a
# few images, scores them, and converts the model to ONNX to make sure the browser version will work.
# If it ends with "DRY RUN OK", set DRY_RUN = False and click "Save Version" -> "Save & Run All (Commit)".
# The full run trains in the background (you can close the tab) and stops itself before Kaggle's 12-hour limit.
# To continue a stopped run: "Add Input" -> "Your Work" -> this notebook's previous version, then commit again;
# it resumes from the last checkpoint.
#
# Data licence: xBD is CC BY-NC-SA 4.0 (non-commercial, share-alike); its imagery is from the Maxar Open Data
# Program (CC BY-NC 4.0). The trained model will be published under CC BY-NC-SA 4.0, non-commercial only.
# Cite: Gupta et al., "Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery", CVPR
# Workshops 2019, pp. 10-17. Model design follows the xView2 winners' Siamese U-Net (1st place code is MIT);
# this is our own simpler single-model version in plain PyTorch.

DRY_RUN = True           # True = short test on a few images; False = full training
CROP = 512               # training crops cut from the 1024 x 1024 images
BATCH = 16               # across both GPUs
EPOCHS = 40
LR = 3e-4
EVAL_EVERY = 4           # score on the validation images every N epochs
VAL_IMAGES = 300         # validation images (from the official "hold" split) scored during training
DAMAGE_REPEAT = 2        # show images containing minor or major damage this many times per epoch (rarest classes)
TIME_LIMIT_H = 11.0      # stop safely before Kaggle's 12 h limit
SEED = 42

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime", "shapely"], check=True)

import os, json, glob, math, time, random
from multiprocessing import Pool
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader
import torchvision
from shapely import wkt as shapely_wkt

T0 = time.time()
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NGPU = torch.cuda.device_count()
print("Device:", DEV, NGPU, "GPU(s)", torch.cuda.get_device_name(0) if DEV == "cuda" else "")
assert DEV == "cuda" or DRY_RUN, "Turn on the GPU accelerator in the right panel."
OUT = "/kaggle/working"; CK = os.path.join(OUT, "ckpt"); os.makedirs(CK, exist_ok=True)
MASKS = "/tmp/xbd_masks"; os.makedirs(MASKS, exist_ok=True)   # local disk, rebuilt each run (about a minute)

# Pixel classes. "un-classified" buildings have no definition in the paper: they are ignored (not trained on, not scored).
CLASSES = ["background", "no damage", "minor damage", "major damage", "destroyed"]
SUBTYPE = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4, "un-classified": 255}
IGNORE = 255

# ---------- 1. find the image pairs and their labels ----------
pres = sorted(glob.glob("/kaggle/input/**/*_pre_disaster.png", recursive=True))
assert pres, "No xBD images found: add the dataset qianlanzz/xbd-dataset as an input (right panel -> Add Input)."
labels = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/*_post_disaster.json", recursive=True)}
SPLITS = ("tier1", "tier3", "test", "hold")
pairs, seen = {s: [] for s in SPLITS}, set()
for pre in pres:
    name = os.path.basename(pre).replace("_pre_disaster.png", "")
    split = next((s for s in SPLITS if f"/{s}/" in pre), None)
    post = pre.replace("_pre_disaster.png", "_post_disaster.png")
    lab = labels.get(name + "_post_disaster.json")
    if split is None or name in seen or not os.path.exists(post) or lab is None: continue
    if Image.open(pre).mode != "RGB": continue   # this copy also has one-channel label masks with the photos' names
    seen.add(name); pairs[split].append({"name": name, "pre": pre, "post": post, "label": lab})
for s in SPLITS: print(f"{s}: {len(pairs[s])} pairs")
assert len(pairs["tier1"]) > 0 and len(pairs["hold"]) > 0 and len(pairs["test"]) > 0, "a split is missing"
print("Expected (official): tier1 2799, tier3 6369, test 933, hold 933")

# ---------- 2. draw each image's buildings into a label mask (0 background, 1-4 damage, 255 ignored) ----------
def rasterise(p):
    out = os.path.join(MASKS, p["name"] + ".png")
    js = json.load(open(p["label"]))
    m = Image.new("L", (1024, 1024), 0); d = ImageDraw.Draw(m)
    feats = sorted(js["features"]["xy"], key=lambda f: SUBTYPE.get(f["properties"].get("subtype", "no-damage"), 1) % 255)
    counts = [0] * 5
    for f in feats:   # un-classified first, then no damage ... destroyed, so the worse label wins where shapes overlap
        v = SUBTYPE.get(f["properties"].get("subtype", "no-damage"), 1)
        g = shapely_wkt.loads(f["wkt"])
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if poly.is_empty or len(poly.exterior.coords) < 3: continue
            d.polygon([(x, y) for x, y in poly.exterior.coords], fill=v)
        if v != IGNORE: counts[v] += 1
    if not os.path.exists(out): m.save(out)
    return p["name"], counts

lim = {"tier1": 24, "tier3": 0, "test": 8, "hold": 8} if DRY_RUN else None
for s in SPLITS:
    random.Random(SEED).shuffle(pairs[s])
    if lim: pairs[s] = pairs[s][:lim[s]]
everything = [p for s in SPLITS for p in pairs[s]]
t = time.time()
with Pool(4) as pool: stats = dict(pool.map(rasterise, everything, chunksize=16))
print(f"Label masks drawn for {len(everything)} pairs in {time.time()-t:.0f}s")
for s in SPLITS:
    c = np.sum([stats[p["name"]] for p in pairs[s]], axis=0) if pairs[s] else np.zeros(5)
    print(f"  {s} buildings: " + ", ".join(f"{CLASSES[i]} {int(c[i]):,}" for i in range(1, 5)))

train = pairs["tier1"] + pairs["tier3"]
rare = [p for p in train if stats[p["name"]][2] + stats[p["name"]][3] > 0]
train_list = train + rare * (DAMAGE_REPEAT - 1)
val, test, hold = pairs["hold"][:VAL_IMAGES], pairs["test"], pairs["hold"]
print(f"train {len(train)} pairs ({len(train_list)} with repeats; {len(rare)} contain minor/major damage) | "
      f"val {len(val)} (from hold) | test {len(test)} | hold {len(hold)}")

# ---------- 3. data ----------
def load_rgb(path): return np.asarray(Image.open(path).convert("RGB"))
class PairDS(Dataset):
    # Paths are kept in fixed-width numpy string arrays, not a Python list of dicts: data-loader worker processes copy
    # Python objects they touch, which slowly filled the memory and killed the first full run at epoch 26.
    def __init__(self, items, train=False):
        self.pre = np.array([p["pre"] for p in items]); self.post = np.array([p["post"] for p in items])
        self.name = np.array([p["name"] for p in items]); self.train = train
    def __len__(self): return len(self.name)
    def __getitem__(self, k):
        pre, post = load_rgb(str(self.pre[k])), load_rgb(str(self.post[k]))
        m = np.asarray(Image.open(os.path.join(MASKS, str(self.name[k]) + ".png")))
        if self.train:
            H, W = m.shape
            ys, xs = np.nonzero((m >= 2) & (m <= 4))
            if len(ys) and random.random() < 0.5:   # half the time, centre the crop on damage (the rare part)
                i = random.randrange(len(ys)); cy, cx = ys[i], xs[i]
                y0 = int(np.clip(cy - CROP // 2 + random.randint(-128, 128), 0, H - CROP)); x0 = int(np.clip(cx - CROP // 2 + random.randint(-128, 128), 0, W - CROP))
            else:
                y0, x0 = random.randint(0, H - CROP), random.randint(0, W - CROP)
            # a small random shift of the after-image, like the misalignment between real before/after images
            dy, dx = random.randint(-4, 4), random.randint(-4, 4)
            py0, px0 = int(np.clip(y0 + dy, 0, H - CROP)), int(np.clip(x0 + dx, 0, W - CROP))
            pre, m = pre[y0:y0 + CROP, x0:x0 + CROP], m[y0:y0 + CROP, x0:x0 + CROP]
            post = post[py0:py0 + CROP, px0:px0 + CROP]
            k90 = random.randint(0, 3)
            flip_h, flip_v = random.random() < 0.5, random.random() < 0.5
            def aug(a):
                a = np.rot90(a, k90)
                if flip_h: a = a[:, ::-1]
                if flip_v: a = a[::-1]
                return np.ascontiguousarray(a)
            pre, post, m = aug(pre), aug(post), aug(m)
        x = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
        pre_t, post_t = x(pre), x(post)
        if self.train:   # independent brightness/contrast changes: before and after are often different sensors and seasons
            for t_ in (pre_t, post_t):
                t_.mul_(random.uniform(0.85, 1.15)).add_(random.uniform(-0.06, 0.06)).clamp_(0, 1)
        return pre_t, post_t, torch.from_numpy(m.astype(np.int64))

dl_tr = DataLoader(PairDS(train_list, train=True), batch_size=BATCH, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)   # fresh workers each epoch
print(f"Data ready ({time.time()-T0:.0f}s)")

# ---------- 4. model: Siamese U-Net (one ResNet34 encoder shared by both images) ----------
class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(torch.cat([x, skip], 1) if skip is not None else x)

class SiamUNet(nn.Module):
    """Inputs: before and after images, RGB, values 0..1, any size divisible by 32. Output: 5 class scores per pixel."""
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)            # /2, 64
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4   # /4..32
        ch = [64, 64, 128, 256, 512]
        # fuse before, after and their difference at each scale
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(3 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)) for c in ch])
        self.d4, self.d3, self.d2, self.d1 = Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 48)
        self.d0 = Up(48, 0, 32)
        self.head = nn.Conv2d(32, len(CLASSES), 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def encode(self, x):
        x = (x - self.mean) / self.std
        f0 = self.stem(x); f1 = self.l1(self.pool(f0)); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
        return [f0, f1, f2, f3, f4]
    def forward(self, pre, post):
        a, b = self.encode(pre), self.encode(post)
        f = [m(torch.cat([x, y, y - x], 1)) for m, x, y in zip(self.fuse, a, b)]
        x = self.d4(f[4], f[3]); x = self.d3(x, f[2]); x = self.d2(x, f[1]); x = self.d1(x, f[0]); x = self.d0(x)
        return self.head(x)

net = SiamUNet().to(DEV)
model = nn.DataParallel(net) if NGPU > 1 else net
print(f"Model: {sum(p.numel() for p in net.parameters())/1e6:.1f}M parameters")

# ---------- 5. loss: weighted cross-entropy + Dice for buildings and for each damage level ----------
CE_W = torch.tensor([0.5, 1.0, 3.0, 3.0, 2.0], device=DEV)   # rarer damage levels count more
def loss_fn(logits, y):
    ce = F.cross_entropy(logits, y, weight=CE_W, ignore_index=IGNORE)
    valid = (y != IGNORE).unsqueeze(1).float()
    p = logits.float().softmax(1) * valid
    oh = F.one_hot(y.clamp(max=4), 5).permute(0, 3, 1, 2).float() * valid
    def dice(a, b): return 1 - (2 * (a * b).sum() + 1) / (a.sum() + b.sum() + 1)
    loc = dice(p[:, 1:].sum(1), oh[:, 1:].sum(1))
    dmg = sum(dice(p[:, c], oh[:, c]) for c in range(1, 5)) / 4
    return ce + 0.5 * loc + 0.5 * dmg

# ---------- 6. scoring: the xView2 formula, 0.3 x building F1 + 0.7 x harmonic mean of the four damage F1s ----------
@torch.no_grad()
def evaluate(items, bs=4):
    model.eval(); tp = torch.zeros(5, device=DEV); fp = torch.zeros(5, device=DEV); fn = torch.zeros(5, device=DEV)
    loc = torch.zeros(3, device=DEV)   # tp, fp, fn for "is a building"
    dl = DataLoader(PairDS(items), batch_size=bs, num_workers=2)
    for pre, post, y in dl:
        pre, post, y = pre.to(DEV), post.to(DEV), y.to(DEV)
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            pred = model(pre, post).argmax(1)
        valid = y != IGNORE
        gb, pb = (y >= 1) & (y <= 4) & valid, (pred >= 1) & valid
        loc += torch.stack([(gb & pb).sum(), (~gb & pb & valid).sum(), (gb & ~pb).sum()]).float()
        for c in range(1, 5):   # damage is scored on true building pixels only, as in xView2
            g, q = gb & (y == c), gb & (pred == c)
            tp[c] += (g & q).sum(); fp[c] += (~g & q).sum(); fn[c] += (g & ~q).sum()
    f1 = lambda t, p_, n: float(2 * t / (2 * t + p_ + n)) if (2 * t + p_ + n) > 0 else 0.0
    loc_f1 = f1(*loc)
    per = [f1(tp[c], fp[c], fn[c]) for c in range(1, 5)]
    dmg_f1 = 4 / sum(1 / (x + 1e-6) for x in per)
    model.train()
    return {"score": 0.3 * loc_f1 + 0.7 * dmg_f1, "loc_f1": loc_f1, "dmg_f1": dmg_f1,
            **{f"f1_{CLASSES[c].replace(' ', '_')}": per[c - 1] for c in range(1, 5)}}

# ---------- 7. training, with checkpoints so a stopped run can resume ----------
epochs = 1 if DRY_RUN else EPOCHS
steps_per_epoch = 3 if DRY_RUN else len(dl_tr)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
total, warm = epochs * steps_per_epoch, min(500, steps_per_epoch)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
start, best, history = 0, -1.0, []
# Any attached last.pt counts (a previous version's output, or an uploaded dataset); the one furthest along wins.
prev = sorted(set(glob.glob("/kaggle/input/**/last.pt", recursive=True)) | ({os.path.join(CK, "last.pt")} if os.path.exists(os.path.join(CK, "last.pt")) else set()))
if prev and not DRY_RUN:
    found = [(torch.load(f, map_location="cpu", weights_only=False)["epoch"], f) for f in prev]
    for e, f in found: print(f"  checkpoint found: {f} (finished epoch {e})")
    prev = [max(found)[1]]
    ck = torch.load(prev[-1], map_location=DEV, weights_only=False)
    net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
    print(f"Resumed from {prev[-1]} at epoch {start} (best validation score so far {best:.4f})")
    # keep the best model only if it really belongs to this run (its score matches the checkpoint's best)
    for b in glob.glob(os.path.join(os.path.dirname(prev[-1]), "best.pt")):
        if abs(torch.load(b, map_location="cpu", weights_only=False)["val"]["score"] - best) < 1e-6 and not os.path.exists(os.path.join(CK, "best.pt")):
            os.system(f"cp '{b}' '{CK}/'"); print("  best model so far restored from", b)

def save(name, epoch):
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "best": best, "history": history}, os.path.join(CK, name))

model.train()
for ep in range(start, epochs):
    t, run, n = time.time(), 0.0, 0
    for i, (pre, post, y) in enumerate(dl_tr):
        pre, post, y = pre.to(DEV, non_blocking=True), post.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            logits = model(pre, post)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run += loss.item(); n += 1
        if DRY_RUN and i + 1 >= steps_per_epoch: break
        if i % 100 == 0: print(f"  epoch {ep} step {i}/{len(dl_tr)} loss {run/n:.3f}", flush=True)
    rec = {"epoch": ep, "loss": run / max(1, n), "min": (time.time() - t) / 60}
    try: rec["ram_gb"] = round(int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 1e6, 1)
    except Exception: pass
    if DRY_RUN or (ep + 1) % EVAL_EVERY == 0 or ep == epochs - 1:
        rec.update(evaluate(val))
        if rec["score"] > best:
            best = rec["score"]; torch.save({"model": net.state_dict(), "epoch": ep, "val": rec}, os.path.join(CK, "best.pt"))
    history.append(rec); print(rec, flush=True)
    save("last.pt", ep); json.dump(history, open(os.path.join(OUT, "history.json"), "w"), indent=1)
    hours = (time.time() - T0) / 3600
    if not DRY_RUN and hours + 1.5 * rec["min"] / 60 > TIME_LIMIT_H and ep < epochs - 1:
        print(f"Stopping at epoch {ep} to stay inside the time limit ({hours:.1f} h). Resume as described at the top."); sys.exit(0)

# ---------- 8. final scores with the best model on the official test and hold splits (full 1024 x 1024 images) ----------
bp = os.path.join(CK, "best.pt")
if os.path.exists(bp) and abs(torch.load(bp, map_location="cpu", weights_only=False)["val"]["score"] - best) < 1e-6:
    net.load_state_dict(torch.load(bp, map_location=DEV, weights_only=False)["model"]); print("Final scores use the best model (validation", round(best, 4), ")")
else:
    print("Best model file not available: final scores use the last epoch's model")
res = {"classes": CLASSES, "crop": CROP, "epochs_trained": len(history), "best_val_score": best,
       "test": evaluate(test), "hold": evaluate(hold),
       "note": ("xView2-style pixel scores on the official splits: score = 0.3 x building F1 + 0.7 x harmonic mean of the four "
                "damage F1s, damage scored on true building pixels. 'un-classified' buildings are ignored. The official splits "
                "share disasters with training, so scores on a new disaster will be lower (published tests: minor F1 about 20% "
                "lower, major about 50% lower). Reference, same formula: xView2 1st place 0.804 on test (12-model ensemble), "
                "its best single ResNet34 model 0.789. Natural disasters only: not trained on conflict damage.")}
print("TEST RESULTS", json.dumps(res["test"], indent=1)); print("HOLD RESULTS", json.dumps(res["hold"], indent=1))
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ---------- 9. save the model and check that it converts to ONNX (for the browser) and gives the same answer ----------
os.makedirs(os.path.join(OUT, "best_model"), exist_ok=True)
torch.save(net.state_dict(), os.path.join(OUT, "best_model", "siamunet_resnet34.pt"))
json.dump({"arch": "SiamUNet-ResNet34", "classes": CLASSES, "input": "pre, post: float32 [1,3,H,W], RGB, 0..1, H and W divisible by 32",
           "output": "logits [1,5,H,W]", "trained_crop": CROP}, open(os.path.join(OUT, "best_model", "config.json"), "w"), indent=1)
import onnxruntime as ort
cpu = SiamUNet(pretrained=False).eval(); cpu.load_state_dict(net.state_dict())
a, b = torch.rand(1, 3, 512, 512), torch.rand(1, 3, 512, 512)
onx = os.path.join(OUT, "best_model", "damage_fp32.onnx")
# dynamo=False: the classic exporter, which handles dynamic image sizes reliably (newer PyTorch defaults to the new one)
torch.onnx.export(cpu, (a, b), onx, input_names=["pre", "post"], output_names=["logits"], opset_version=17, dynamo=False,
                  dynamic_axes={"pre": {2: "h", 3: "w"}, "post": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})
with torch.no_grad(): ref = cpu(a, b).numpy()
got = ort.InferenceSession(onx, providers=["CPUExecutionProvider"]).run(None, {"pre": a.numpy(), "post": b.numpy()})[0]
print(f"ONNX check: {os.path.getsize(onx)/1e6:.0f} MB, max difference from PyTorch {np.abs(got - ref).max():.5f}, "
      f"same class on {100 * (got.argmax(1) == ref.argmax(1)).mean():.2f}% of pixels")
print("DRY RUN OK: set DRY_RUN = False and commit." if DRY_RUN else "Training finished.")
