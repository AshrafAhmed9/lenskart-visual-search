import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import control, demo_loop, ops
from app.search import Engine


@pytest.fixture
def demo(tmp_path, monkeypatch):
    db = demo_loop.tiny_demo_db(tmp_path)
    with closing(sqlite3.connect(db)) as con:
        # Enough other matches that the engine doesn't fill empty slots with near matches.
        con.executemany("INSERT INTO products (product_id,name,color,shape) VALUES (?, 'Black oval', 'black', 'oval')",
                        [(f"X{i}",) for i in range(5)])
        con.commit()
    monkeypatch.setenv("APP_DB", db)
    monkeypatch.setenv("REVIEWER_PIN", "proof-test")
    app = FastAPI()
    app.include_router(control.router)
    app.include_router(ops.router)
    with TestClient(app) as client:
        yield db, client


def login(client):
    assert client.post("/ops/api/login", json={"pin": "proof-test"}).status_code == 200


MEMORY = "/control/api/proof/memory"
TIERS = "/control/api/proof/tiers"
ROLLBACK = "/control/api/rollback/"


@pytest.mark.parametrize("url", [MEMORY, TIERS, ROLLBACK + "1"])
def test_proof_requires_pin_and_marker_row(demo, url):
    db, client = demo
    assert client.post(url, json={"role": "catalogue"}).status_code == 403
    login(client)
    with closing(sqlite3.connect(db)) as con:
        for sql in ("DELETE FROM demo_marker", "DROP TABLE demo_marker"):
            con.execute(sql)
            con.commit()
            assert client.post(url).status_code == 403
            assert not con.execute("SELECT 1 FROM sqlite_master WHERE name='fixes'").fetchone()


def test_memory_reopens_and_repeats_with_new_shoppers(demo):
    db, client = demo
    login(client)
    with closing(sqlite3.connect(db)) as con:
        for _ in range(2):
            data = client.post(MEMORY).json()
            assert data["passed"] and data["restored"] and data["simulated"]
            steps = data["steps"]
            assert [s["step"] for s in steps] == list(range(1, 9))
            a, b, reject, a2, b2, shared, off, restored = steps
            assert a["score"] == b["score"] == b2["score"] == restored["score"] > 0
            assert not a2["visible"] and not off["visible"]
            assert a["exact_count"] == b2["exact_count"] == off["exact_count"] + 1
            assert reject["run_id"] == a["run_id"]
            assert con.execute("SELECT rel,dst FROM edges WHERE id=?", (reject["edge_id"],)).fetchone() == (
                "rejected", "frame:" + data["product_id"])
            assert set(shared["edge_ids"]) == {r[0] for r in con.execute(
                "SELECT id FROM edges WHERE rel='corrected_to' AND active=1")}
            for step in steps:
                assert con.execute("SELECT 1 FROM trace_steps WHERE run_id=? AND name='request_total'",
                                   (step["run_id"],)).fetchone()
        assert con.execute("SELECT COUNT(DISTINCT src) FROM edges WHERE rel='rejected'").fetchone()[0] == 2
        assert not con.execute("SELECT 1 FROM dead_ends").fetchone()


def test_memory_restores_edges_when_search_raises(demo, monkeypatch):
    db, client = demo
    login(client)
    original = Engine.search

    def interrupt(engine, *args, **kwargs):
        if engine.borrowed.execute("SELECT 1 FROM edges WHERE rel='corrected_to' AND active=0").fetchone():
            raise RuntimeError("interrupted")
        return original(engine, *args, **kwargs)

    monkeypatch.setattr(Engine, "search", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        client.post(MEMORY)
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT SUM(active) FROM edges WHERE rel='corrected_to'").fetchone()[0] == 2


def test_tiers_rollback_and_review(demo):
    db, client = demo
    login(client)
    data = client.post(TIERS).json()
    assert data["simulated"]
    denied, auto, queue = data["steps"]
    assert [s["tier"] for s in data["steps"]] == [3, 1, 2]
    assert denied["decision"] == "deny" and denied["before"] == denied["after"] == auto["before"]
    assert auto["after"] != auto["before"] and auto["outcome"] == "published"
    assert auto["guard"]["allow"] and "staging regression passed" in auto["reasons"][-1]
    assert queue["outcome"] == "queued" and not queue["edge_ids"]
    with closing(sqlite3.connect(db)) as con:
        for s in data["steps"]:
            assert con.execute("SELECT 1 FROM trace_steps WHERE run_id=?", (s["run_id"],)).fetchone()
        assert [row[0] for row in con.execute("SELECT id FROM edges WHERE rel='corrected_to' AND active=1")] == auto["edge_ids"]
        url = ROLLBACK + str(auto["fix_id"])
        result = client.post(url).json()
        assert result["restored"] and result["after"] == denied["before"]
        assert not con.execute("SELECT 1 FROM edges WHERE rel='corrected_to' AND active=1").fetchone()
        assert client.post(url).status_code == 404
        approval = {"fix_id": queue["fix_id"], "expected_hash": queue["expected_hash"]}
        assert client.post("/ops/api/approve", json=dict(approval, expected_hash="wrong")).json()["outcome"] == "denied"
        assert client.post("/ops/api/approve", json=approval).json()["outcome"] == "published"
        assert client.post(ROLLBACK + str(queue["fix_id"])).status_code == 404
        assert con.execute("SELECT status,simulated FROM fixes WHERE id=?", (queue["fix_id"],)).fetchone() == (
            "published", 1)


def test_rollback_reports_other_catalogue_changes(demo):
    db, client = demo
    login(client)
    _, auto, queue = client.post(TIERS).json()["steps"]
    approval = {"fix_id": queue["fix_id"], "expected_hash": queue["expected_hash"]}
    assert client.post("/ops/api/approve", json=approval).json()["outcome"] == "published"
    result = client.post(ROLLBACK + str(auto["fix_id"])).json()
    assert result["outcome"] == "rolled_back" and not result["restored"]
    assert result["baseline"] == auto["before"] != result["after"]
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT source FROM edges WHERE rel='corrected_to' AND active=1").fetchall() == [
            ("fix:%s" % queue["fix_id"],)]
