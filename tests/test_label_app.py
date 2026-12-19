import importlib
import json

from fastapi.testclient import TestClient

from app.catalog import load_catalog
from app.sampling import N_DEV, N_TOTAL, pick_sample
from tests.test_catalog import row, write_csv


def make_env(tmp_path, monkeypatch, n=80):
    images = tmp_path / "img"
    images.mkdir()
    rows = []
    for i in range(n):
        pid = f"P{i:03d}"
        (images / f"{pid}_front.jpg").write_bytes(b"jpg")
        (images / f"{pid}_side.jpg").write_bytes(b"jpg")
        rows.append(row(product_id=pid, frame_color="Transparent" if i % 4 == 0 else "Black",
                        frame_shape="Geometric" if i % 3 == 0 else "Round"))
    csvp = tmp_path / "c.csv"
    write_csv(csvp, rows)
    db = tmp_path / "t.db"
    load_catalog(csvp, db, images)
    monkeypatch.setenv("APP_DB", str(db))
    monkeypatch.setenv("LABELS_PATH", str(tmp_path / "labels.jsonl"))
    import app.main as m
    return importlib.reload(m)


GOOD = dict(transparency="opaque", colour="black", pastel="no", shape="round", shape2=None)


def test_sample_fixed_seed_and_split(tmp_path, monkeypatch):
    m = make_env(tmp_path, monkeypatch)
    from app.catalog import load_products
    prods = load_products(m.DB)
    a, b = pick_sample(prods), pick_sample(prods)
    assert a == b and len(a) == N_TOTAL
    assert sum(1 for x in a if x["split"] == "dev") == N_DEV
    assert len({x["product_id"] for x in a}) == N_TOTAL


def test_label_saved_survives_reload_and_hides_catalogue_fields(tmp_path, monkeypatch):
    m = make_env(tmp_path, monkeypatch)
    c = TestClient(m.app)
    items = c.get("/api/items").json()
    first = items["items"][0]["product_id"]
    assert set(items["items"][0]) == {"product_id", "split", "label"}
    assert c.post("/api/label", json={"product_id": first, **GOOD}).status_code == 200
    assert c.post("/api/label", json={"product_id": first, **{**GOOD, "colour": "nope"}}).status_code == 422
    assert c.post("/api/label", json={"product_id": "P999", **GOOD}).status_code == 404
    assert c.get("/img/P999/front").status_code == 404
    assert c.get(f"/img/{first}/front").status_code == 200
    m2 = importlib.reload(m)  # restart
    again = TestClient(m2.app).get("/api/items").json()
    assert again["done"] == 1 and again["items"][0]["label"]["colour"] == "black"
    assert json.loads((tmp_path / "labels.jsonl").read_text().splitlines()[0])["product_id"] == first
    assert "text/html" in TestClient(m2.app).get("/label").headers["content-type"]
