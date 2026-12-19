import json
import sqlite3

from fastapi.testclient import TestClient

from app import catalog, main


def make_catalog(path, tmp_path):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"test image path only")
    con = sqlite3.connect(path)
    con.executescript(catalog.SCHEMA)
    rows = [
        ("A", "Anchor", "eyeframe", "cat_eye", "pink", "[\"pink\"]", "medium", 1000),
        ("B", "Cheaper", "eyeframe", "cat_eye", "pink", "[\"pink\"]", "medium", 800),
        ("C", "Wrong size", "eyeframe", "cat_eye", "pink", "[\"pink\"]", "large", 700),
        ("D", "Excluded colour", "eyeframe", "cat_eye", "red", "[\"red\"]", "medium", 700),
        ("E", "Wrong shape", "eyeframe", "round", "pink", "[\"pink\"]", "medium", 700),
        ("F", "Wrong kind", "sunglasses", "cat_eye", "pink", "[\"pink\"]", "medium", 700),
        ("G", "Over budget", "eyeframe", "cat_eye", "pink", "[\"pink\"]", "medium", 950),
        ("H", "Pastel match", "eyeframe", "cat_eye", "pink", "[\"pink\"]", "medium", 900),
        ("I", "Wrong hue pastel", "eyeframe", "cat_eye", "blue", "[\"blue\"]", "medium", 900),
    ]
    con.executemany("INSERT INTO products (product_id,name,kind,shape,color,colors,size_group,price,front_path) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    [(*row, str(image)) for row in rows])
    con.execute("CREATE TABLE tags (product_id,trait,value,confidence,source,evidence,model,image_hash,needs_review,created_at)")
    evidence = json.dumps({"pixels": {"front": {"ok": True, "pastel": 0.75}}})
    con.execute("INSERT INTO tags VALUES ('H','pastel','0.75',0.9,'vision+pixels',?,'m','h',0,0)", (evidence,))
    con.execute("INSERT INTO tags VALUES ('I','pastel','0.75',0.9,'vision+pixels',?,'m','h',0,0)", (evidence,))
    con.commit()
    con.close()


def test_alternatives_preserve_budget_size_and_exclusions(tmp_path, monkeypatch):
    db = str(tmp_path / "alternatives.db")
    make_catalog(db, tmp_path)
    monkeypatch.setenv("APP_DB", db)
    before = sqlite3.connect(db).execute("select product_id,price,size_group,shape,kind,color from products order by product_id").fetchall()
    client = TestClient(main.app)
    response = client.post("/api/alternatives", json={"product_id": "A", "change": "cheaper",
                                                      "size": "medium", "price_max": 850,
                                                      "avoid_colours": ["red"]})
    assert response.status_code == 200
    body = response.json()
    assert [r["product_id"] for r in body["results"]] == ["B"]
    assert body["kept"] == ["shape=cat_eye", "kind=eyeframe", "size=medium", "price_max=₹850", "avoid_colours=red"]
    assert body["results"][0]["changed"][0].startswith("price=")
    assert body["results"][0]["price"] < 850 and "medium" in body["results"][0]["evidence"][-1]
    con = sqlite3.connect(db)
    after = con.execute("select product_id,price,size_group,shape,kind,color from products order by product_id").fetchall()
    assert after == before
    assert con.execute("select count(*) from edges where rel='corrected_to'").fetchone()[0] == 0
    con.close()


def test_alternatives_require_pastel_evidence_and_keep_anchor_hue(tmp_path, monkeypatch):
    db = str(tmp_path / "pastel.db")
    make_catalog(db, tmp_path)
    monkeypatch.setenv("APP_DB", db)
    response = TestClient(main.app).post("/api/alternatives", json={"product_id": "A", "change": "pastel",
                                                                     "size": "medium"})
    assert response.status_code == 200
    body = response.json()
    assert [r["product_id"] for r in body["results"]] == ["H"]
    assert body["results"][0]["changed"][0].startswith("pastel=")
    assert "pink" in body["results"][0]["colour"]


def test_alternatives_returns_no_match_instead_of_relaxing_filters(tmp_path, monkeypatch):
    db = str(tmp_path / "no-match.db")
    make_catalog(db, tmp_path)
    monkeypatch.setenv("APP_DB", db)
    response = TestClient(main.app).post("/api/alternatives", json={"product_id": "A", "change": "cheaper",
                                                                     "size": "small", "price_max": 500,
                                                                     "avoid_colours": ["pink", "red"]})
    assert response.status_code == 200
    body = response.json()
    assert body["results"] == []
    assert "No constraints were relaxed" in body["reason"]
