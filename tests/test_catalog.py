import csv
import sqlite3

import pytest

from app.catalog import (load_catalog, merge_brands, normalise_color,
                         normalise_material, normalise_size)

COLS = ["customer_id", "customer_name", "face_shape", "product_id", "product_name",
        "brand_name", "classification", "product_gender", "frame_shape", "frame_type",
        "frame_material", "frame_color", "frame_size", "lenskart_price", "market_price",
        "image_url", "side_image_url"]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def row(**kw):
    base = dict(customer_id="C1", customer_name="A", face_shape="Round", product_id="P1",
                product_name="x", brand_name="Vincent Chase", classification="eyeframe",
                product_gender="Men", frame_shape="Round", frame_type="Full Rim",
                frame_material="Acetate", frame_color="Black", frame_size="Medium",
                lenskart_price="500", market_price="900",
                image_url="https://a/b.jpg", side_image_url="https://a/c.jpg")
    base.update(kw)
    return base


def test_brand_merge_and_case():
    m = merge_brands(["Vincent Chase Online", "Vincent Chase", "Lenskart STUDIO",
                      "Lenskart Studio Online", "Lenskart Studio Online"])
    assert m["Vincent Chase Online"] == m["Vincent Chase"] == "Vincent Chase"
    assert m["Lenskart STUDIO"] == m["Lenskart Studio Online"] == "Lenskart Studio"


def test_colour_material_size():
    assert normalise_color("Black Gold") == ("black", ["black", "gold"])
    assert normalise_color("Gray")[0] == "grey"
    assert normalise_color("Shiny Transparent Pink") == ("transparent", ["transparent", "pink"])
    assert normalise_color("") == (None, [])
    assert normalise_color("Blaze") == ("other", [])
    assert normalise_material("Italian Acetate") == ("acetate", "acetate")
    assert normalise_material("Stainless Steel") == ("stainless steel", "metal")
    assert normalise_material("PC")[0] == "polycarbonate"
    assert normalise_material("") == (None, None)
    assert normalise_size("Extra  Wide") == ("extra wide", "large")
    assert normalise_size("") == (None, None)


def test_loader_flags_and_tables(tmp_path):
    images = tmp_path / "img"
    images.mkdir()
    (images / "P1_front.jpg").write_bytes(b"x")
    (images / "P1_side.jpg").write_bytes(b"x")
    csvp = tmp_path / "c.csv"
    write_csv(csvp, [
        row(),
        row(customer_id="C2", brand_name="Vincent Chase Online"),  # duplicate product, new customer
        row(product_id="P2", frame_size="", frame_color="", image_url="http://bad\x01url"),
        row(product_id="P3", lenskart_price="n/a", side_image_url=""),
        row(product_id=""),  # no id: skipped, not a crash
    ])
    db = tmp_path / "t.db"
    rep = load_catalog(csvp, db, images)
    assert rep["products"] == 3 and rep["rows_skipped"] == 1 and rep["customers"] == 2
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    p = {r["product_id"]: r for r in con.execute("select * from products")}
    assert p["P1"]["flags"] == "" and p["P1"]["front_path"]
    assert p["P1"]["brand"] == "Vincent Chase"
    assert "missing_size" in p["P2"]["flags"] and "missing_color" in p["P2"]["flags"]
    assert "missing_front_photo" in p["P2"]["flags"] and "bad_url" in p["P2"]["flags"]
    assert "missing_price" in p["P3"]["flags"] and p["P3"]["price"] is None
    assert p["P1"]["color_raw"] == "Black" and p["P1"]["material_raw"] == "Acetate"
    assert con.execute("select count(*) from customers").fetchone()[0] == 2
    assert con.execute("select count(*) from purchases").fetchone()[0] == 4


def test_loader_rejects_csv_without_product_id(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_catalog(p, tmp_path / "x.db", tmp_path)
