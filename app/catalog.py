"""Load a catalogue CSV into SQLite: one row per product, customers separate.

Usage: python -m app.catalog path/to.csv [--db data/app.db] [--images data/images]
Bad rows and missing photos are recorded as flags, never raised.
"""
import argparse
import csv
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

DEFAULT_DB = "data/app.db"
DEFAULT_IMAGES = "data/images"

COLOR_WORDS = {
    "black": "black", "brown": "brown", "blue": "blue", "transparent": "transparent",
    "crystal": "transparent", "clear": "transparent", "gunmetal": "gunmetal",
    "gold": "gold", "silver": "silver", "red": "red", "grey": "grey", "gray": "grey",
    "purple": "purple", "violet": "purple", "green": "green", "tortoise": "tortoise",
    "demi": "tortoise", "pink": "pink", "rose": "pink", "white": "white",
    "orange": "orange", "copper": "orange", "yellow": "yellow",
}
MATERIALS = [  # (substring, canonical); first hit wins
    ("titanium", "titanium"), ("stainless", "stainless steel"), ("wire", "metal"),
    ("metal", "metal"), ("steel", "stainless steel"), ("acetate", "acetate"),
    ("tr90", "tr90"), ("tr 90", "tr90"), ("polycarbonate", "polycarbonate"),
    ("trivex", "polycarbonate"), ("pc", "polycarbonate"), ("ultem", "ultem"),
    ("rubber", "rubber"), ("non-metal", "plastic"), ("non metal", "plastic"),
]
MATERIAL_GROUP = {
    "titanium": "metal", "stainless steel": "metal", "metal": "metal",
    "acetate": "acetate", "tr90": "plastic", "polycarbonate": "plastic",
    "ultem": "plastic", "rubber": "plastic", "plastic": "plastic",
}
SIZES = {"extra narrow": "small", "narrow": "small", "medium": "medium",
         "wide": "large", "extra wide": "large"}

PRODUCT_COLS = ["product_name", "brand_name", "collection_group", "classification",
                "product_gender", "frame_shape", "frame_type", "frame_material",
                "temple_material", "frame_color", "frame_size", "market_price",
                "lenskart_price", "image_url", "side_image_url", "model_name",
                "catalog_bridge_mm", "catalog_frame_width_mm",
                "catalog_lens_width_mm", "catalog_temple_length_mm"]
CUSTOMER_COLS = ["customer_name", "customer_gender", "age_years", "age_band", "zone",
                 "face_shape", "skin_tone", "face_proportion", "brow_eye_gap",
                 "canthal_tilt", "nose_alar", "nose_length", "philtrum", "facial_hair",
                 "vision", "astigmatism", "sph_right", "cyl_right", "axis_right",
                 "sph_left", "cyl_left", "axis_left", "pd_mm", "pd_band"]

SCHEMA = """
DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS customers; DROP TABLE IF EXISTS purchases;
CREATE TABLE products (
  product_id TEXT PRIMARY KEY, name TEXT, brand TEXT, brand_raw TEXT,
  kind TEXT, gender TEXT, shape TEXT, shape_raw TEXT, rim TEXT, rim_raw TEXT,
  material TEXT, material_group TEXT, material_raw TEXT,
  temple_material TEXT, temple_material_raw TEXT,
  color TEXT, colors TEXT, color_raw TEXT,
  size TEXT, size_group TEXT, size_raw TEXT,
  price REAL, market_price REAL, collection TEXT, model_name TEXT,
  bridge_mm REAL, frame_width_mm REAL, lens_width_mm REAL, temple_length_mm REAL,
  image_url TEXT, side_image_url TEXT, front_path TEXT, side_path TEXT, flags TEXT
);
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, %s);
CREATE TABLE purchases (customer_id TEXT, product_id TEXT, purchase_date TEXT);
""" % ", ".join(f"{c} TEXT" for c in CUSTOMER_COLS)


def _s(v):
    return (v or "").strip()


def _num(v):
    try:
        return float(_s(v))
    except ValueError:
        return None


def clean_brand(raw: str) -> str:
    return re.sub(r"\s+online$", "", _s(raw), flags=re.I).strip()


def merge_brands(raw_brands) -> dict:
    """Map each raw brand to one canonical spelling: strip ' Online', then
    group case-insensitively and keep the most common spelling in each group."""
    groups: dict[str, Counter] = {}
    for raw in raw_brands:
        b = clean_brand(raw)
        groups.setdefault(b.casefold(), Counter())[b] += 1
    canon = {k: c.most_common(1)[0][0] for k, c in groups.items()}
    return {raw: canon[clean_brand(raw).casefold()] for raw in set(raw_brands)}


def normalise_color(raw: str):
    """-> (primary, all_colours). Unknown words are ignored; no match -> ('other', [])
    when raw is non-empty, (None, []) when empty."""
    raw = _s(raw)
    if not raw:
        return None, []
    found = []
    for tok in re.findall(r"[a-z]+", raw.lower()):
        c = COLOR_WORDS.get(tok)
        if c and c not in found:
            found.append(c)
    if not found:
        return "other", []
    return found[0], found


def normalise_material(raw: str):
    r = _s(raw).lower()
    if not r:
        return None, None
    for sub, canon in MATERIALS:
        if sub == "pc":
            if re.search(r"\bpc\b", r):
                return canon, MATERIAL_GROUP[canon]
        elif sub in r:
            return canon, MATERIAL_GROUP[canon]
    return "other", None


def normalise_size(raw: str):
    r = re.sub(r"\s+", " ", _s(raw).lower())
    return (r, SIZES[r]) if r in SIZES else (None, None)


def _bad_url(u: str) -> bool:
    u = _s(u)
    return (not u) or (not re.match(r"https?://\S+$", u)) or bool(re.search(r"[\x00-\x1f\x7f\s]", u))


def find_photo(images_dir: Path, pid: str, view: str):
    for ext in (".jpg", ".jpeg", ".png"):
        p = images_dir / f"{pid}_{view}{ext}"
        if p.is_file() and p.stat().st_size > 0:
            return str(p)
    return None


def load_catalog(csv_path, db_path=DEFAULT_DB, images_dir=DEFAULT_IMAGES) -> dict:
    csv_path, images_dir = Path(csv_path), Path(images_dir)
    with open(csv_path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows or "product_id" not in rows[0]:
        raise ValueError("CSV needs a product_id column and at least one row")

    skipped = 0
    prods: dict[str, dict] = {}
    for r in rows:
        pid = _s(r.get("product_id"))
        if not pid:
            skipped += 1
            continue
        cur = prods.setdefault(pid, {})
        for c in PRODUCT_COLS:  # first non-empty value wins
            if not cur.get(c) and _s(r.get(c)):
                cur[c] = _s(r.get(c))
    brand_map = merge_brands([p.get("brand_name", "") for p in prods.values()])

    db_dir = Path(db_path).parent
    db_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    flag_counts: Counter = Counter()
    for pid, p in prods.items():
        flags = []
        color, colors = normalise_color(p.get("frame_color"))
        if color is None:
            flags.append("missing_color")
        material, mgroup = normalise_material(p.get("frame_material"))
        tmat, _ = normalise_material(p.get("temple_material"))
        size, sgroup = normalise_size(p.get("frame_size"))
        if size is None:
            flags.append("missing_size")
        front = find_photo(images_dir, pid, "front")
        side = find_photo(images_dir, pid, "side")
        if not front:
            flags.append("missing_front_photo")
        if not side:
            flags.append("missing_side_photo")
        if _bad_url(p.get("image_url", "")) or _bad_url(p.get("side_image_url", "")):
            flags.append("bad_url")
        price = _num(p.get("lenskart_price"))
        if price is None:
            flags.append("missing_price")
        flag_counts.update(flags)
        raw_brand = p.get("brand_name", "")
        con.execute(
            "INSERT INTO products VALUES (" + ",".join("?" * 34) + ")",
            (pid, p.get("product_name"), brand_map.get(raw_brand, clean_brand(raw_brand)),
             raw_brand, _s(p.get("classification")).lower() or None,
             _s(p.get("product_gender")).lower() or None,
             _s(p.get("frame_shape")).lower() or None, p.get("frame_shape"),
             _s(p.get("frame_type")).lower() or None, p.get("frame_type"),
             material, mgroup, p.get("frame_material"), tmat, p.get("temple_material"),
             color, json.dumps(colors), p.get("frame_color"),
             size, sgroup, p.get("frame_size"),
             price, _num(p.get("market_price")), p.get("collection_group"),
             p.get("model_name"), _num(p.get("catalog_bridge_mm")),
             _num(p.get("catalog_frame_width_mm")), _num(p.get("catalog_lens_width_mm")),
             _num(p.get("catalog_temple_length_mm")),
             p.get("image_url"), p.get("side_image_url"), front, side, ",".join(flags)))

    seen = set()
    for r in rows:
        cid = _s(r.get("customer_id"))
        if not cid:
            continue
        if cid not in seen:
            seen.add(cid)
            con.execute(
                "INSERT INTO customers VALUES (" + ",".join("?" * (len(CUSTOMER_COLS) + 1)) + ")",
                (cid, *[_s(r.get(c)) for c in CUSTOMER_COLS]))
        pid = _s(r.get("product_id"))
        if pid:
            con.execute("INSERT INTO purchases VALUES (?,?,?)", (cid, pid, _s(r.get("purchase_date"))))
    con.commit()
    con.close()
    return {"rows": len(rows), "products": len(prods), "customers": len(seen),
            "rows_skipped": skipped, "flags": dict(flag_counts)}


def connect(db_path=DEFAULT_DB) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def load_products(db_path=DEFAULT_DB) -> list[dict]:
    con = connect(db_path)
    out = []
    for r in con.execute("SELECT * FROM products ORDER BY product_id"):
        d = dict(r)
        d["colors"] = json.loads(d["colors"] or "[]")
        d["flags"] = [x for x in (d["flags"] or "").split(",") if x]
        out.append(d)
    con.close()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    a = ap.parse_args()
    print(json.dumps(load_catalog(a.csv, a.db, a.images), indent=2))
