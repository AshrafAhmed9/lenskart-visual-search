"""Shape blend measured from the front photo with plain geometry (no model, no cost).

Segment the two lens openings (holes in the frame mask), measure the lens outline, and map the numbers to
weights over the shape vocabulary with hand-set ramps. Stored as its own evidence source ('geometry', trait
'shape_geometry'); the tagger's shape is never overwritten.

  python -m app.geometry --db data/app_tagged.db

Features per lens, averaged over both lenses:
  aspect   bbox width / height
  fill     mask area / bbox area (circle 0.785, rectangle 1.0)
  corner   mean mask coverage of the four bbox corner patches (round low, boxy high)
  lift     how much higher the outer top edge sits than the inner one, share of height (cat-eye upsweep)
  taper    mean width of the bottom half / top half (aviator teardrop < 1)
Browline and geometric are not measured: the lens outline alone can't tell them.
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from app.pixels import BG_DELTA_E, MAX_W, MIN_HOLE_FRAC, rgb_to_lab

SOURCE = "geometry"
TRAIT = "shape_geometry"
PATCH = 0.2          # corner patch size, share of the lens bbox side
SIDE_BAND = 0.3      # outer/inner share of the lens width used for the top-edge lift

# Hand-set ramps (lo -> 0, hi -> 1), chosen on photos and the dev split.
BOXY = (0.22, 0.36)        # corner coverage: below lo fully round-edged, above hi fully boxy
ASPECT_WIDE = (1.30, 1.45)  # aspect: at lo a square/round, at hi a rectangle/oval
ROUND_ASPECT = (1.30, 1.10)  # aspect at which a rounded outline stops being "round" (0) and is fully round (1)
LIFT = (0.03, 0.08)
TAPER = (0.88, 0.80)       # bottom/top width; narrower bottom -> aviator
USE_MIN_CONF = 0.3         # search uses geometry weights only at or above this confidence
CONF_MIN_LENS_DIFF = 0.25   # left/right lens disagreement that costs all confidence


def ramp(x, lo, hi):
    """0 at lo, 1 at hi, linear between; works whichever way round lo and hi are."""
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def lens_masks(img: Image.Image):
    """-> ((left mask, right mask) cropped and levelled, 'holes' | 'silhouette'), or None when no pair is found."""
    img = img.convert("RGB")
    if img.width > MAX_W:
        img = img.resize((MAX_W, round(img.height * MAX_W / img.width)), Image.BILINEAR)
    lab = rgb_to_lab(np.asarray(img))
    h, w = lab.shape[:2]
    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                             lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
    mask = np.linalg.norm(lab - np.median(border, axis=0), axis=-1) > BG_DELTA_E
    mask = ndimage.binary_opening(mask, iterations=1)
    return _lenses_from_frame(mask, h * w)


def _lenses_from_frame(mask: np.ndarray, area_total: int):
    filled = ndimage.binary_fill_holes(mask)
    holes, n = ndimage.label(filled & ~mask)
    found = []
    for i, sl in enumerate(ndimage.find_objects(holes), start=1):
        if sl is None:
            continue
        m = holes[sl] == i
        m = ndimage.binary_opening(m, iterations=2)  # cut thin leaks into the rim
        lbl, k = ndimage.label(m)
        if k > 1:
            m = lbl == (1 + int(np.argmax(ndimage.sum(m, lbl, range(1, k + 1)))))
        area = int(m.sum())
        if area < MIN_HOLE_FRAC * area_total:
            continue
        ys, xs = np.where(m)
        found.append((area, (sl[1].start + xs.mean(), sl[0].start + ys.mean()), m))
    found.sort(key=lambda t: -t[0])
    if len(found) < 2 or found[1][0] < 0.5 * found[0][0]:
        return _silhouette_halves(filled)
    (_, (x0, y0), m0), (_, (x1, y1), m1) = sorted(found[:2], key=lambda t: t[1][0])
    # level the glasses: rotate both lenses by the tilt of the line between their centres
    return _level(m0, m1, x0, y0, x1, y1), "holes"


def _level(m0, m1, x0, y0, x1, y1):
    tilt = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    return tuple(_crop(ndimage.rotate(m.astype(float), tilt, order=1, reshape=True) > 0.5) for m in (m0, m1))


def _silhouette_halves(filled: np.ndarray):
    """Sunglasses with solid lenses have no openings. Take the filled outline (temples opened away), split it at
    the bridge and treat each half as a lens. Less exact than real openings, so it gets a lower confidence."""
    ys, xs = np.where(filled)
    if xs.size == 0:
        return None
    r = max(3, round(0.06 * (ys.max() - ys.min() + 1)))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    body = ndimage.binary_opening(filled, structure=(xx * xx + yy * yy) <= r * r)
    lbl, k = ndimage.label(body)
    if k == 0:
        return None
    body = lbl == (1 + int(np.argmax(ndimage.sum(body, lbl, range(1, k + 1)))))
    ys, xs = np.where(body)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if not 1.8 <= (x1 - x0) / (y1 - y0) <= 4.5:
        return None
    lo, hi = x0 + round(0.35 * (x1 - x0)), x0 + round(0.65 * (x1 - x0))
    heights = body[:, lo:hi].sum(axis=0)
    c = lo + int(np.argmin(heights))
    left, right = body[:, :c], body[:, c:]
    if left.sum() == 0 or right.sum() == 0 or min(left.sum(), right.sum()) < 0.6 * max(left.sum(), right.sum()):
        return None
    cy = [np.where(m)[0].mean() for m in (left, right)]
    cx = [np.where(m)[1].mean() + o for m, o in ((left, 0), (right, c))]
    return _level(_crop(left), _crop(right), cx[0], cy[0], cx[1], cy[1]), "silhouette"


def _crop(m):
    ys, xs = np.where(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def lens_features(m: np.ndarray, outer_left: bool) -> dict:
    H, W = m.shape
    area = float(m.sum())
    ph, pw = max(2, round(PATCH * H)), max(2, round(PATCH * W))
    corners = [m[:ph, :pw], m[:ph, -pw:], m[-ph:, :pw], m[-ph:, -pw:]]
    cov = [float(c.mean()) for c in corners]
    top = np.where(m.any(axis=0), m.argmax(axis=0), np.nan)  # first row with mask, per column
    band = max(2, round(SIDE_BAND * W))
    outer, inner = (top[:band], top[-band:]) if outer_left else (top[-band:], top[:band])
    lift = float((np.nanmean(inner) - np.nanmean(outer)) / H)
    widths = m.sum(axis=1).astype(float)
    taper = float(widths[H // 2:].mean() / max(widths[:H // 2].mean(), 1.0))
    return {"aspect": W / H, "fill": area / (H * W), "corner": float(np.mean(cov)),
            "corner_top": float(np.mean(cov[:2])), "corner_bottom": float(np.mean(cov[2:])),
            "lift": lift, "taper": taper}


def features(img: Image.Image):
    """-> (features averaged over both lenses, left/right disagreement) or None."""
    found = lens_masks(img)
    if found is None:
        return None
    pair, how = found
    a, b = lens_features(pair[0], True), lens_features(pair[1], False)
    f = {k: (a[k] + b[k]) / 2 for k in a}
    f["lens_diff"] = abs(a["aspect"] - b["aspect"]) / f["aspect"] + abs(a["corner"] - b["corner"])
    f["silhouette"] = float(how == "silhouette")
    return f


def weights_from_features(f: dict) -> dict:
    """Hand-set rules: outline boxiness and aspect pick among square, rectangle, round, oval; the
    upsweep and taper then pull weight toward cat_eye and aviator."""
    boxy = ramp(f["corner"], *BOXY)
    wide = ramp(f["aspect"], *ASPECT_WIDE)
    roundish = ramp(f["aspect"], *ROUND_ASPECT)
    w = {"square": boxy * (1 - wide), "rectangle": boxy * wide,
         "round": (1 - boxy) * roundish, "oval": (1 - boxy) * (1 - roundish)}
    cat = ramp(f["lift"], *LIFT)
    avi = ramp(f["taper"], *TAPER)
    w = {k: v * (1 - cat) * (1 - avi) for k, v in w.items()}
    w["cat_eye"] = cat * (1 - avi * 0.5)
    w["aviator"] = avi * (1 - cat * 0.5)
    tot = sum(w.values()) or 1.0
    from app.tagging import SHAPES
    return {s: round(w.get(s, 0.0) / tot, 4) for s in SHAPES}


def confidence(f: dict) -> float:
    """0.8 for a clean pair of similar lenses, down to 0 as the two lenses disagree."""
    c = 0.8 * (1 - ramp(f["lens_diff"], 0.0, CONF_MIN_LENS_DIFF))
    return round(c * (0.75 if f.get("silhouette") else 1.0), 3)


def measure(path_or_img) -> dict | None:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    f = features(img)
    if f is None:
        return None
    w = weights_from_features(f)
    return {"weights": w, "top": max(w, key=w.get), "confidence": confidence(f),
            "features": {k: round(v, 3) for k, v in f.items()}}


def fill_db(db: str, root: str = ".") -> dict:
    con = sqlite3.connect(db)
    rows = con.execute("SELECT product_id, front_path FROM products WHERE front_path IS NOT NULL").fetchall()
    # the front photo is the product shot; skip what the tagger is sure isn't eyewear (a case, a cloth)
    not_frame = {r[0] for r in con.execute("SELECT product_id FROM tags WHERE trait='item_type' AND "
                                           "value NOT IN ('frame','sunglasses') AND confidence>=0.8")}
    rows = [r for r in rows if r[0] not in not_frame]
    done = skipped = 0
    for pid, fp in rows:
        p = Path(root) / fp
        try:
            r = measure(p) if p.exists() else None
        except OSError:
            r = None
        con.execute("DELETE FROM tags WHERE product_id=? AND trait=?", (pid, TRAIT))
        if r is None:
            skipped += 1
            continue
        con.execute("INSERT INTO tags (product_id,trait,value,confidence,source,evidence,model,needs_review,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (pid, TRAIT, r["top"], r["confidence"], SOURCE,
                     json.dumps({"weights": r["weights"], "features": r["features"]}), "geometry-v1", 0, time.time()))
        done += 1
    con.commit()
    return {"frames": len(rows), "measured": done, "no_lens_pair": skipped}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--root", default=".", help="folder the products' front_path values are relative to")
    a = ap.parse_args(argv)
    print(json.dumps(fill_db(a.db, a.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
