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
import threading
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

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
    return None


def decode_upload(data: bytes) -> Image.Image:
    """JPEG, PNG or WebP up to 8 MB and 30 megapixels -> RGB image, in memory only."""
    if not data:
        raise PhotoError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise PhotoError("The photo is larger than 8 MB. Please send a smaller one.")
    kind = _sniff(data[:16])
    if not kind:
        raise PhotoError("Please upload a JPEG, PNG or WebP photo.")
    try:
        im = Image.open(io.BytesIO(data))
        if im.format != kind:
            raise PhotoError("The file does not look like a photo.")
        if im.size[0] * im.size[1] > MAX_PIXELS:
            raise PhotoError("The photo has too many pixels. Please send one under 30 megapixels.")
        if kind == "JPEG":
            im.draft("RGB", (SIZE * 2, SIZE * 2))  # decode at reduced size
        return _flatten(im)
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
