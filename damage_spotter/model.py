"""The model: downloaded once from Hugging Face into a cache folder and checked against its SHA-256."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Ghongha007/damage-spotter-siamunet/resolve/main/damage_int8.onnx"
SHA256 = "b45433b5df2ea5ba46ea53bfa7e08ef4e5eb33fe0a0aa6938d682a92f61ef1cc"
LICENCE = "CC BY-NC-SA 4.0 (non-commercial use only); trained on xBD"


def cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / "damage-spotter"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def path(quiet=False):
    p = cache_dir() / "damage_int8.onnx"
    if p.exists() and _sha(p) == SHA256:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    if not quiet:
        print(f"Downloading the model (about 26 MB, once) from {URL}", file=sys.stderr)
    req = urllib.request.Request(URL, headers={"User-Agent": "damage-spotter"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total, got = int(r.headers.get("content-length") or 0), 0
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
            got += len(b)
            if not quiet and total:
                print(f"\r  {got * 100 // total}%", end="", file=sys.stderr)
    if not quiet:
        print(file=sys.stderr)
    if _sha(tmp) != SHA256:
        tmp.unlink()
        raise SystemExit("The downloaded model doesn't match its checksum. Try again, or pass --model with your own copy.")
    tmp.replace(p)
    return p


def session(model_path=None, threads=0, quiet=False):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path or path(quiet)), so, providers=["CPUExecutionProvider"])
