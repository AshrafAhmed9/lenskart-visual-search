import json

import sqlite3

from app.search import Engine
from app import graph
from tests.test_catalog import row, write_csv
from app.catalog import load_catalog


def _db(tmp_path):
    records = [
        row(product_id="CONFLICT", product_name="Light Pink Full Rim Round", frame_shape="Round",
            frame_color="Red", image_url="https://example.test/a.jpg", side_image_url="https://example.test/b.jpg"),
        row(product_id="MULTI", product_name="Black Red Full Rim Round", frame_shape="Round",
            frame_color="Black Red", image_url="https://example.test/c.jpg", side_image_url="https://example.test/d.jpg"),
        row(product_id="CORRECTED", product_name="Pink Full Rim Round", frame_shape="Round",
            frame_color="Black", image_url="https://example.test/e.jpg", side_image_url="https://example.test/f.jpg"),
        row(product_id="MULTI_CONFLICT", product_name="Pink Blue Full Rim Round", frame_shape="Round",
            frame_color="Red", image_url="https://example.test/g.jpg", side_image_url="https://example.test/h.jpg"),
        row(product_id="DARK_TEMPLE", product_name="Silver Full Rim Round", frame_shape="Round",
            frame_color="Silver", image_url="https://example.test/i.jpg", side_image_url="https://example.test/j.jpg"),
        row(product_id="BLACK_LENS_ONLY", product_name="Pink Frame with Black Lens Full Rim Round", frame_shape="Round",
            frame_color="Pink", image_url="https://example.test/k.jpg", side_image_url="https://example.test/l.jpg"),
        row(product_id="PHOTO_MULTI", product_name="Black Gold Full Rim Round", frame_shape="Round",
            frame_color="Black", image_url="https://example.test/m.jpg", side_image_url="https://example.test/n.jpg"),
    ]
    csvp, db = tmp_path / "catalogue.csv", tmp_path / "catalogue.db"
    write_csv(csvp, records)
    load_catalog(csvp, db, tmp_path)
    con = sqlite3.connect(db)
    graph.init(con)
    con.execute("CREATE TABLE tags (product_id TEXT, trait TEXT, value TEXT, confidence REAL, source TEXT, "
                "evidence TEXT, model TEXT, image_hash TEXT, needs_review INTEGER, created_at REAL, "
                "PRIMARY KEY(product_id,trait))")
    evidence = json.dumps({"front": {"value": "pink", "confidence": 0.85},
                           "side": {"value": "pink", "confidence": 0.85},
                           "pixels": {"front": {"ok": True, "colour_family": "orange"}}})
    multi_evidence = json.dumps({"front": {"value": "black", "confidence": 0.8},
                                 "side": {"value": "black", "confidence": 0.85}})
    secondary_evidence = json.dumps({"front": {"value": "gold", "confidence": 0.75},
                                     "side": {"value": "gold", "confidence": 0.8}})
    con.execute("INSERT INTO tags (product_id,trait,value,confidence,source,evidence,model,image_hash,needs_review,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("CONFLICT", "colour", "pink", 0.684, "vision_two_view", evidence, "test", "h", 1, 1))
    con.execute("INSERT INTO tags (product_id,trait,value,confidence,source,evidence,model,image_hash,needs_review,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("DARK_TEMPLE", "secondary_colour", "black", 0.88, "vision_two_view", evidence, "test", "h2", 0, 1))
    con.execute("INSERT INTO tags (product_id,trait,value,confidence,source,evidence,model,image_hash,needs_review,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("PHOTO_MULTI", "colour", "black", 0.97, "vision_two_view", multi_evidence, "test", "h3", 0, 1))
    con.execute("INSERT INTO tags (product_id,trait,value,confidence,source,evidence,model,image_hash,needs_review,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("PHOTO_MULTI", "secondary_colour", "gold", 0.95, "vision_two_view", secondary_evidence, "test", "h4", 0, 1))
    con.execute("INSERT INTO edges (src,rel,dst,weight,source,active,ts) VALUES(?,?,?,?,?,?,?)",
                ("frame:CORRECTED", "corrected_to", "trait:colour=red", 1, "reviewer", 1, 1))
    con.commit()
    con.close()
    return str(db)


def test_catalogue_colour_disputed_by_name_and_review_photo_is_neither_exact_nor_close(tmp_path):
    engine = Engine(_db(tmp_path))
    for query in ("red round frames", "pink round frames"):
        result = engine.search(query, trace_on=False)
        assert "CONFLICT" not in [card["product_id"] for card in result["results"]]


def test_multicolour_and_authoritative_correction_remain_searchable(tmp_path):
    engine = Engine(_db(tmp_path))
    red = engine.search("red round frames", trace_on=False)
    assert "MULTI" in [card["product_id"] for card in red["results"]]
    assert "CORRECTED" in [card["product_id"] for card in red["results"]]
    assert "MULTI_CONFLICT" not in [card["product_id"] for card in red["results"]]
    gold = engine.search("gold round frames", trace_on=False)
    assert gold["exact_count"] == 0
    relaxed_card = next(card for card in gold["results"] if card["product_id"] == "PHOTO_MULTI")
    assert relaxed_card["close_match"]
    assert any("colour is black, asked gold" in reason for reason in relaxed_card["why"])


def test_avoided_disputed_catalogue_colour_remains_a_hard_exclusion(tmp_path):
    engine = Engine(_db(tmp_path))
    result = engine.search("round frames not red", trace_on=False)
    assert "CONFLICT" not in [card["product_id"] for card in result["results"]]


def test_avoid_uses_frame_name_and_secondary_but_not_black_lens_text(tmp_path):
    engine = Engine(_db(tmp_path))
    result = engine.search("round frames not black", trace_on=False)
    ids = [card["product_id"] for card in result["results"]]
    assert "DARK_TEMPLE" not in ids
    assert "BLACK_LENS_ONLY" in ids
