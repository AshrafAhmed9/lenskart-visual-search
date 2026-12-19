import json
import sqlite3

import pytest

from app import alternatives, catalog, config, graph


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    db = tmp_path / "alternatives.db"
    images = tmp_path / "images"
    images.mkdir()
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE products (
          product_id TEXT PRIMARY KEY, name TEXT, brand TEXT, kind TEXT, gender TEXT,
          shape TEXT, shape_raw TEXT, rim TEXT, rim_raw TEXT, material TEXT, material_group TEXT,
          material_raw TEXT, temple_material TEXT, temple_material_raw TEXT, color TEXT, colors TEXT,
          color_raw TEXT, size TEXT, size_group TEXT, size_raw TEXT, price REAL, market_price REAL,
          collection TEXT, model_name TEXT, bridge_mm REAL, frame_width_mm REAL, lens_width_mm REAL,
          temple_length_mm REAL, image_url TEXT, side_image_url TEXT, front_path TEXT, side_path TEXT, flags TEXT
        );
        CREATE TABLE tags (
          product_id TEXT, trait TEXT, value TEXT, confidence REAL, source TEXT, evidence TEXT,
          model TEXT, image_hash TEXT, needs_review INTEGER, created_at REAL,
          PRIMARY KEY(product_id, trait)
        );
    """)
    def add(pid, price, *, shape="rectangle", kind="eyeglasses", size="medium", color="pink", rim="full",
            material="acetate", transparency=None, pastel=None, front=True):
        path = images / f"{pid}.jpg" if front else None
        if path:
            path.write_bytes(b"photo")
        con.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pid, pid, "brand", kind, "unisex", shape, shape, rim, rim, material, material, material,
                     material, material, color, json.dumps([color]), color, size, size, size, price, price,
                     "collection", None, 18, 136, 52, 140, None, None, str(path) if path else None, None, ""))
        for trait, value in (("transparency", transparency), ("pastel", pastel)):
            if value is not None:
                con.execute("INSERT INTO tags VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (pid, trait, str(value), .95, "photo", "{}", "test", "hash", 0, 1))
    add("A", 2000, transparency="opaque", pastel=.1)
    add("CHEAPER", 1500, color="pink")
    add("TOO_EXPENSIVE", 2500, color="pink")
    add("WRONG_SIZE", 1200, size="large", color="pink")
    add("WRONG_SHAPE", 1000, shape="round", color="pink")
    add("AVOID", 1100, color="black")
    add("NO_PHOTO", 900, front=False, color="pink")
    add("PASTEL_PINK", 2100, color="pink", pastel=.8)
    add("PASTEL_BLUE", 1900, color="blue", pastel=.9)
    add("CLEAR", 1800, color="pink", transparency="transparent")
    add("CAT_CLEAR", 1700, color="pink")
    # This photo measurement must not supersede an explicit negative correction.
    add("CORRECTED_NO_PASTEL", 1600, color="pink", pastel=.9)
    graph.init(con)
    con.execute("INSERT INTO edges(src,rel,dst,weight,source,active,ts) VALUES(?,?,?,?,?,?,?)",
                ("frame:CORRECTED_NO_PASTEL", "corrected_to", "trait:pastel=0.1", 1, "reviewer", 1, 1))
    # Catalog transparency is deliberately not evidence for the clearer choice.
    con.execute("UPDATE products SET color='transparent', colors='[\"transparent\"]' WHERE product_id='CAT_CLEAR'")
    con.commit()
    con.close()
    monkeypatch.setattr(config, "db_path", lambda: str(db))
    return str(db)


def call(product_id="A", change="cheaper", **kwargs):
    return alternatives.alternatives(alternatives.AlternativesRequest(product_id=product_id, change=change, **kwargs))


def test_cheaper_preserves_shape_size_budget_and_avoids(catalogue):
    result = call(price_max=1800, avoid_colours=["black"])
    ids = [r["product_id"] for r in result["results"]]
    assert "CHEAPER" in ids
    assert "TOO_EXPENSIVE" not in ids and "WRONG_SIZE" not in ids and "AVOID" not in ids
    item = next(r for r in result["results"] if r["product_id"] == "CHEAPER")
    assert item["saving"] == 500
    assert "shape=rectangle" in item["kept"]
    assert "size=medium" in item["kept"]
    assert item["changed"] == ["price=₹1500 (anchor ₹2000)"]
    assert "price_max=₹1800" in result["kept"]


def test_pastel_requires_verified_same_hue_and_correction_is_authoritative(catalogue):
    result = call(change="pastel")
    assert [r["product_id"] for r in result["results"]] == ["PASTEL_PINK"]
    assert "pixel" not in " ".join(result["results"][0]["evidence"])


def test_clearer_requires_photo_verified_transparency_and_anchor_not_already_clear(catalogue):
    result = call(change="clearer")
    assert [r["product_id"] for r in result["results"]] == ["CLEAR"]
    assert result["results"][0]["evidence"][0].startswith("photo tag says transparent")
    already = call(product_id="CLEAR", change="clearer")
    assert already["results"] == []
    assert "already verified" in already["reason"]


def test_no_silent_relax_and_unknown_anchor_size_stays_unknown(catalogue, monkeypatch):
    con = catalog.connect(config.db_path())
    con.execute("UPDATE products SET size=NULL,size_group=NULL WHERE product_id='A'")
    con.commit()
    con.close()
    # This input still needs a known shape/kind, but no size is invented in the payload.
    result = call(product_id="A", change="cheaper", size=None, price_max=1000)
    assert result["results"] == []
    assert "No constraints were relaxed" in result["reason"]
    assert result["anchor"]["size_band"] is None


def test_missing_anchor_and_bad_size_fail_clearly(catalogue):
    with pytest.raises(Exception) as exc:
        call(product_id="MISSING")
    assert getattr(exc.value, "status_code", None) == 404
    with pytest.raises(Exception) as exc:
        call(size="extra wide")
    assert getattr(exc.value, "status_code", None) == 422
