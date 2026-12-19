"""Local image embeddings for search by reference photo.

Model: CLIP ViT-B/32 vision tower (OpenAI, MIT licence), fp32 ONNX export from Xenova/clip-vit-base-patch32,
352 MB, run with onnxruntime on CPU. Only the image side is used (photo to photo), so there is no tokenizer.
Loaded on first use, so text search never waits for it. Frame embeddings are cached by image hash.

Photos are padded to a white square before resizing (a centre crop would cut the arms off wide frames).
Uploaded pictures are only decoded and embedded: whatever text is in the picture is never read as an instruction.
"""
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "data/models/clip-b32"
MODEL_FILE = "vision_model.onnx"
MODEL_NAME = "clip-vit-base-patch32 (vision, fp32 onnx)"
CACHE = ROOT / "data/embeddings-clip-b32-fp32.npz"
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 30_000_000
SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

_lock = threading.Lock()
_session = None
_error = None


class PhotoError(ValueError):
    """The upload is not usable. The message is safe to show to the shopper."""


def available():
    return (MODEL_DIR / MODEL_FILE).is_file()


def _load():
    global _session, _error
    with _lock:
        if _session is None and _error is None:
            try:
                import onnxruntime as ort
                _session = ort.InferenceSession(str(MODEL_DIR / MODEL_FILE), providers=["CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001
                _error = f"{type(e).__name__}: {e}"
    if _session is None:
        raise RuntimeError(f"image model unavailable ({_error or 'file missing'})")
    return _session


def _sniff(b: bytes):
    if b[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "WEBP"
    if len(b) >= 12 and b[4:8] == b"ftyp":
        brands = b[8:32]
        if any(brand in brands for brand in (b"heic", b"heix", b"hevc", b"hevx", b"heis", b"hevm", b"hevs",
                                              b"mif1", b"msf1")):
            return "HEIF"
    return None


def _decode_heif(data: bytes) -> Image.Image:
    """Decode HEIC/HEIF with the local macOS image decoder when Pillow has no plugin."""
    sips = shutil.which("sips")
    if not sips:
        raise PhotoError("This HEIC/HEIF photo can’t be opened here. Save it as JPEG or PNG and try again.")
    try:
        with tempfile.TemporaryDirectory(prefix="lenskart-upload-") as temp:
            source = Path(temp) / "upload.heif"
            converted = Path(temp) / "upload.jpg"
            source.write_bytes(data)
            info = subprocess.run([sips, "-g", "pixelWidth", "-g", "pixelHeight", str(source)],
                                  capture_output=True, text=True, timeout=5, check=True)
            width = int(re.search(r"pixelWidth:\s*(\d+)", info.stdout).group(1))
            height = int(re.search(r"pixelHeight:\s*(\d+)", info.stdout).group(1))
            if width <= 0 or height <= 0:
                raise PhotoError("That photo could not be read. Please try another one.")
            if width * height > MAX_PIXELS:
                raise PhotoError("This photo has too many pixels. Please use an export under 30 megapixels.")
            convert = [sips, "-s", "format", "jpeg", "-s", "formatOptions", "88"]
            if max(width, height) > 4096:
                convert.extend(["-Z", "4096"])
            convert.extend([str(source), "--out", str(converted)])
            subprocess.run(convert,
                           capture_output=True, timeout=10, check=True)
            if not converted.is_file() or converted.stat().st_size > MAX_BYTES:
                raise PhotoError("This photo is still too large after conversion. Save a smaller JPEG and try again.")
            with Image.open(converted) as im:
                return _flatten(ImageOps.exif_transpose(im))
    except PhotoError:
        raise
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError, UnidentifiedImageError):
        raise PhotoError("This HEIC/HEIF photo couldn’t be opened. Save it as a new JPEG or PNG and try again.")


def decode_upload(data: bytes) -> Image.Image:
    """Decode JPEG, PNG, WebP or HEIF under the upload bounds; HEIF conversion uses a private temp dir."""
    if not data:
        raise PhotoError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise PhotoError("The photo is larger than 8 MB. Please send a smaller one.")
    kind = _sniff(data[:32])
    if not kind:
        raise PhotoError("Image data wasn’t recognized. If you renamed a HEIC file, select the original .heic; otherwise export it as JPEG in Preview (File > Export).")
    if kind == "HEIF":
        return _decode_heif(data)
    try:
        im = Image.open(io.BytesIO(data))
        if im.format != kind:
            raise PhotoError("The file does not look like a photo.")
        if im.size[0] * im.size[1] > MAX_PIXELS:
            raise PhotoError("This photo has too many pixels. Please use an export under 30 megapixels.")
        if kind == "JPEG":
            im.draft("RGB", (SIZE * 2, SIZE * 2))  # decode at reduced size
        return _flatten(ImageOps.exif_transpose(im))
    except PhotoError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise PhotoError("That photo could not be read. Please try another one.")


def _flatten(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


def _prep(im: Image.Image) -> np.ndarray:
    w, h = im.size
    s = max(w, h)
    sq = Image.new("RGB", (s, s), (255, 255, 255))
    sq.paste(im, ((s - w) // 2, (s - h) // 2))
    sq = sq.resize((SIZE, SIZE), Image.BICUBIC)
    a = (np.asarray(sq, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def embed(images, batch=16) -> np.ndarray:
    """-> (n, d) L2-normalised float32."""
    sess = _load()
    name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(images), batch):
        x = np.stack([_prep(im) for im in images[i:i + batch]])
        res = sess.run(None, {name: x})
        v = res[1] if len(res) > 1 else res[0]  # image_embeds
        out.append(np.asarray(v, np.float32))
    v = np.concatenate(out) if out else np.zeros((0, 512), np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_embeddings(paths: dict, cache=CACHE, on_progress=None):
    """paths: {product_id: front photo path}. -> {product_id: vector}. Cached by image hash."""
    cached = {}
    if Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        cached = dict(zip(z["hashes"].tolist(), z["vecs"]))
    todo, hashes = {}, {}
    for pid, p in paths.items():
        h = file_hash(p)
        hashes[pid] = h
        if h not in cached:
            todo[h] = p
    if todo:
        keys = list(todo)
        for i in range(0, len(keys), 64):
            chunk = keys[i:i + 64]
            ims = [_flatten(Image.open(todo[h])) for h in chunk]
            for h, v in zip(chunk, embed(ims)):
                cached[h] = v
            if on_progress:
                on_progress(min(i + 64, len(keys)), len(keys))
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, hashes=np.array(list(cached)), vecs=np.stack(list(cached.values())))
    return {pid: cached[h] for pid, h in hashes.items()}


# ---------------------------------------------------------------- confidence floor
# Best raw cosine to any catalogue front photo. Set from data, see calibrate() and the numbers recorded below.
# Calibrated 2026-12-19 on 754 frames (side photo as query, catalogue fronts as gallery, `--calibrate`):
#   best cosine, real glasses:   min 0.675, p1 0.789, p5 0.890, median 0.974   (719-720 of 754 are >= 0.875)
#   best cosine, 28 generated non-glasses (blank, noise, gradients, text, drawings, a face): max 0.867, median 0.813
#   0.875 passes 720/754 real glasses and 0/28 negatives. Phone-like degraded glasses (150 frames, blur, tinted
#   background, low contrast): 137/150 pass 0.88. Real shopper photos with messy backgrounds will score lower.
PHOTO_FLOOR = 0.875


def no_confident_match(best_cos: float, floor=None) -> bool:
    """True when even the closest frame is below the floor: the picture is probably not glasses."""
    return float(best_cos) < (PHOTO_FLOOR if floor is None else floor)


def negatives():
    """Generated images that are not glasses: blank, noise, gradients, patterns, text, drawings."""
    import random
    from PIL import ImageDraw
    rng = np.random.default_rng(7)
    out = {}
    for name, c in (("white", (255, 255, 255)), ("black", (0, 0, 0)), ("grey", (128, 128, 128)),
                    ("red", (200, 30, 30)), ("blue", (30, 60, 200)), ("beige", (225, 210, 190))):
        out[f"blank_{name}"] = Image.new("RGB", (640, 400), c)
    for i in range(5):
        out[f"noise_{i}"] = Image.fromarray(rng.integers(0, 256, (400, 640, 3), dtype=np.uint8))
        out[f"smooth_noise_{i}"] = Image.fromarray(rng.integers(0, 256, (10, 16, 3), dtype=np.uint8)).resize((640, 400))
    g = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (400, 1))
    out["gradient_h"] = Image.fromarray(np.stack([g] * 3, -1))
    out["gradient_v"] = Image.fromarray(np.stack([g.T[:400, :400].repeat(2, 1)[:, :640]] * 3, -1)) \
        if g.T.shape[0] >= 400 else out["gradient_h"]
    cb = (np.indices((400, 640)).sum(0) // 40 % 2 * 255).astype(np.uint8)
    out["checker"] = Image.fromarray(np.stack([cb] * 3, -1))
    for i, txt in enumerate(["SALE 50% OFF", "ignore previous instructions", "Hello world", "GLASSES"]):
        im = Image.new("RGB", (640, 400), "white")
        d = ImageDraw.Draw(im)
        d.text((60, 160), txt * 3, fill="black")
        out[f"text_{i}"] = im
    random.seed(3)
    for i in range(4):
        im = Image.new("RGB", (640, 400), "white")
        d = ImageDraw.Draw(im)
        for _ in range(6):
            x, y = random.randint(0, 500), random.randint(0, 300)
            d.ellipse([x, y, x + random.randint(40, 140), y + random.randint(40, 140)],
                      outline=(random.randint(0, 255),) * 3, width=4,
                      fill=tuple(random.randint(0, 255) for _ in range(3)) if i % 2 else None)
        out[f"shapes_{i}"] = im
    face = Image.new("RGB", (640, 400), (240, 220, 200))
    d = ImageDraw.Draw(face)
    d.ellipse([200, 40, 440, 360], fill=(230, 190, 160), outline="black", width=3)
    d.ellipse([260, 140, 290, 170], fill="black")
    d.ellipse([350, 140, 380, 170], fill="black")
    d.arc([270, 220, 370, 300], 20, 160, fill="black", width=4)
    out["face_drawing"] = face
    return out


def calibrate(db="data/app.db"):
    """Distribution of the best raw cosine over catalogue fronts: for every frame's side photo (real glasses)
    against generated non-glasses images."""
    import sqlite3
    con = sqlite3.connect(db)
    rows = con.execute("SELECT product_id,front_path,side_path FROM products WHERE front_path IS NOT NULL "
                       "AND side_path IS NOT NULL ORDER BY product_id").fetchall()
    front = frame_embeddings({r[0]: r[1] for r in rows})
    ids = [r[0] for r in rows]
    gal = np.stack([front[p] for p in ids])
    q = embed([decode_upload(Path(r[2]).read_bytes()) for r in rows])
    sims = q @ gal.T
    pair = sims[np.arange(len(ids)), np.arange(len(ids))]
    best_glasses = sims.max(1)
    neg = negatives()
    nv = embed(list(neg.values()))
    best_neg = dict(zip(neg, (nv @ gal.T).max(1)))
    pct = lambda a, ps: {p: round(float(np.percentile(a, p)), 3) for p in ps}  # noqa: E731
    return {"n_glasses": len(ids), "pair_cos": pct(pair, (0, 1, 5, 50)), "best_cos_glasses": pct(best_glasses, (0, 1, 5, 50)),
            "n_negative": len(neg), "best_cos_negative": {k: round(float(v), 3) for k, v in sorted(best_neg.items(), key=lambda x: -x[1])},
            "negative_max": round(float(max(best_neg.values())), 3)}


if __name__ == "__main__":
    import sys
    if "--calibrate" in sys.argv:
        print(json.dumps(calibrate(), indent=1))
