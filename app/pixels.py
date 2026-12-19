"""Deterministic measurements on white-background frame photos.

Segment the frame from the background, then report median frame colour in LAB,
lightness, chroma, a 0-1 pastel score and the lens width-to-height ratio.
Pixels never decide transparency. `quality` lists reasons the segmentation
looks wrong; an empty list means nothing looked off.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage

MAX_W = 700
BG_DELTA_E = 12.0      # distance from the background colour that counts as frame
MIN_HOLE_FRAC = 0.002  # smallest lens opening, as a share of the image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def pastel_score(L: float, C: float) -> float:
    """Light and low-to-mid chroma. Grey/white (C near 0) and saturated or dark score 0."""
    light = min(max((L - 55.0) / 25.0, 0.0), 1.0)
    if C < 5:
        chroma = 0.0
    elif C < 14:
        chroma = (C - 5) / 9.0
    elif C <= 32:
        chroma = 1.0
    elif C < 55:
        chroma = (55 - C) / 23.0
    else:
        chroma = 0.0
    return round(light * chroma, 3)


def colour_family(L: float, C: float, h: float) -> str:
    """Coarse family from LAB, used only as a cross-check on the model's colour."""
    if C < 9:
        return "black" if L < 30 else "white" if L > 85 else "grey"
    if L < 22:
        return "black"
    if h < 20 or h >= 345:
        return "pink" if L > 65 else "red"
    if h < 50:
        return "brown" if L < 55 else "pink" if (L > 75 and C < 30) else "orange"
    if h < 75:
        return "brown" if L < 50 else "gold" if C > 30 else "brown"
    if h < 110:
        return "yellow" if L > 70 else "gold"
    if h < 170:
        return "green"
    if h < 260:
        return "blue"
    return "purple"


def measure(path_or_img, view: str = "front") -> dict:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = img.convert("RGB")
    if img.width > MAX_W:
        img = img.resize((MAX_W, round(img.height * MAX_W / img.width)), Image.BILINEAR)
    rgb = np.asarray(img)
    h, w = rgb.shape[:2]
    lab = rgb_to_lab(rgb)
    quality: list[str] = []

    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                             lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    if bg[0] < 88 or math.hypot(bg[1], bg[2]) > 8:
        quality.append("background_not_white")
    dE = np.linalg.norm(lab - bg, axis=-1)
    mask = dE > BG_DELTA_E
    mask = ndimage.binary_opening(mask, iterations=1)
    lbl, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lbl, range(1, n + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= 0.0015 * h * w]
        mask = np.isin(lbl, keep)
    else:
        keep = []
    frac = float(mask.mean())
    out = {"view": view, "fg_fraction": round(frac, 4), "components": len(keep)}
    if frac < 0.01:
        quality.append("nothing_segmented")
        out.update(quality=quality, ok=False)
        return out
    if frac > 0.5:
        quality.append("foreground_too_large")
    ys, xs = np.where(mask)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    if bw < 0.3 * w:
        quality.append("frame_small_in_image")
    if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2:
        quality.append("touches_border")
    if view == "front" and len(keep) > 4:
        quality.append("fragmented_mask")
    if len(keep) == 0:
        quality.append("nothing_segmented")

    core = ndimage.binary_erosion(mask, iterations=2)
    sel = core if core.sum() >= 200 else mask
    med = np.median(lab[sel], axis=0)
    L, a, b = (float(x) for x in med)
    C = math.hypot(a, b)
    H = math.degrees(math.atan2(b, a)) % 360
    out.update(lab=[round(L, 1), round(a, 1), round(b, 1)], lightness=round(L, 1), chroma=round(C, 1),
               hue=round(H, 0), pastel=pastel_score(L, C), colour_family=colour_family(L, C, H),
               bbox_aspect=round(float(bw / bh), 2))

    out["lens_ratio"] = None
    if view == "front":
        filled = ndimage.binary_fill_holes(mask)
        holes, hn = ndimage.label(filled & ~mask)
        boxes = []
        for i, sl in enumerate(ndimage.find_objects(holes), start=1):
            if sl is None:
                continue
            area = int((holes[sl] == i).sum())
            hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if area >= MIN_HOLE_FRAC * h * w and ww > 0 and hh > 0:
                boxes.append((area, ww / hh))
        boxes.sort(reverse=True)
        if len(boxes) >= 2:
            out["lens_ratio"] = round(float(np.mean([r for _, r in boxes[:2]])), 2)
            if boxes[1][0] < 0.5 * boxes[0][0]:
                quality.append("lens_sizes_differ")
        else:
            quality.append("lens_openings_not_found")
    out["quality"] = quality
    out["ok"] = not quality
    return out
