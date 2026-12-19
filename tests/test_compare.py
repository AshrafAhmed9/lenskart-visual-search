import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import catalog, compare, main, ops


def make_db(path, tmp_path):
    image = tmp_path / "red-cat-eye.jpg"
    image.write_bytes(b"photo")
    con = sqlite3.connect(path)
    con.executescript(catalog.SCHEMA)
    rows = [
        ("A", "Red Cat Eye", "eyeframe", "cat eye", "red", '["red"]', "medium", 1200, str(image)),
        ("B", "Red Cat Eye Two", "eyeframe", "cat eye", "red", '["red"]', "medium", 1600, None),
        ("C", "Black Cat Eye", "eyeframe", "cat eye", "black", '["black"]', "medium", 900, None),
        ("D", "Red Rectangle", "eyeframe", "rectangle", "red", '["red"]', "medium", 1100, None),
    ]
    con.executemany("INSERT INTO products (product_id,name,kind,shape,shape_raw,color,colors,color_raw,"
                    "size_group,size,price,front_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(pid, name, kind, shape, shape, color, colors, color, size, size, price, photo)
                     for pid, name, kind, shape, color, colors, size, price, photo in rows])
    con.commit()
    con.close()


def client_for(db, monkeypatch):
    monkeypatch.setattr(main, "DB", str(db))
    monkeypatch.setattr(main, "_engine", None)
    app = FastAPI()
    app.include_router(ops.router)
    app.include_router(compare.router)
    app.get("/api/trace/{run_id}")(main.api_trace)
    return TestClient(app)


def test_compare_route_requires_reviewer_pin(tmp_path, monkeypatch):
    db = tmp_path / "compare.db"
    make_db(db, tmp_path)
    monkeypatch.setenv("REVIEWER_PIN", "compare-test-pin")
    with client_for(db, monkeypatch) as client:
        assert client.post("/control/api/compare", json={"text": "red cat eye frames"}).status_code == 403
        assert client.post("/ops/api/login", json={"pin": "compare-test-pin"}).status_code == 200
        response = client.post("/control/api/compare", json={"text": "red cat eye frames"})
        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "red cat eye frames"
        assert set(data) == {"text", "filter", "keyword", "ours"}
        for method in ("filter", "keyword", "ours"):
            assert data[method]["duration_ms"] >= 0
            assert len(data[method]["results"]) <= 5
            assert all({"product_id", "name", "price", "photo"} <= set(x) for x in data[method]["results"])
        ours = data["ours"]
        assert ours["run_id"] and ours["trace_url"] == f"/api/trace/{ours['run_id']}"
        assert "exact" in ours["results"][0] and "close_match" in ours["results"][0]
        assert ours["exact_count"] >= 1
        assert any(card["photo"] == f"/photo/{card['product_id']}/front" for card in ours["results"])
        trace_response = client.get(ours["trace_url"])
        assert trace_response.status_code == 200
        assert trace_response.json()["run_id"] == ours["run_id"]
        con = sqlite3.connect(db)
        assert con.execute("SELECT COUNT(*) FROM trace_steps WHERE run_id=?", (ours["run_id"],)).fetchone()[0] > 0
        con.close()


def test_compare_no_match_marks_close_cards_and_does_not_queue_private_text(tmp_path, monkeypatch):
    db = tmp_path / "empty.db"
    make_db(db, tmp_path)
    monkeypatch.setenv("REVIEWER_PIN", "compare-test-pin")
    with client_for(db, monkeypatch) as client:
        client.post("/ops/api/login", json={"pin": "compare-test-pin"})
        con = sqlite3.connect(db)
        before = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='dead_ends'").fetchone()[0]
        con.close()
        response = client.post("/control/api/compare", json={"text": "purple oval frames"})
        assert response.status_code == 200
        data = response.json()
        assert data["ours"]["no_match"] is True
        assert all(card["exact"] is False for card in data["ours"]["results"])
        assert data["ours"]["run_id"]
        con = sqlite3.connect(db)
        after_exists = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='dead_ends'").fetchone()[0]
        after = con.execute("SELECT COUNT(*) FROM dead_ends").fetchone()[0] if after_exists else 0
        trace_count = con.execute("SELECT COUNT(*) FROM trace_steps WHERE run_id=?",
                                  (data["ours"]["run_id"],)).fetchone()[0]
        con.close()
        assert after == 0 and after_exists == before
        assert trace_count > 0


def test_compare_rejects_empty_and_oversize_text(tmp_path, monkeypatch):
    db = tmp_path / "validation.db"
    make_db(db, tmp_path)
    monkeypatch.setenv("REVIEWER_PIN", "compare-test-pin")
    with client_for(db, monkeypatch) as client:
        client.post("/ops/api/login", json={"pin": "compare-test-pin"})
        assert client.post("/control/api/compare", json={"text": " "}).status_code == 422
        assert client.post("/control/api/compare", json={"text": "x" * 501}).status_code == 422
