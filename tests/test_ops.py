import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import actions, catalog, ops


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = str(tmp_path / "o.db")
    c = sqlite3.connect(db)
    c.executescript(catalog.SCHEMA)
    c.execute("INSERT INTO products (product_id,name,color,shape,rim) VALUES ('P1','F','black','round','full rim')")
    c.execute("INSERT INTO products (product_id,name,color,shape,rim) VALUES ('P2','G','black','round','full rim')")
    c.execute("CREATE TABLE tags (product_id, trait, value, confidence, source, evidence, model, image_hash, needs_review, created_at)")
    c.commit()
    actions.init(c)
    actions.propose_fix(c, "shopper", {"product_id": "P1", "field": "colour", "new_value": "red"}, "r0")
    c.close()
    monkeypatch.setattr(ops, "DB_PATH", db)
    app = FastAPI()
    app.include_router(ops.router)
    return TestClient(app)


def post(c, path, role, body):
    return c.post(path, json=body, headers={"X-Demo-Role": role}).json()


def test_server_enforces_role(client):
    s = client.get("/ops/api/state").json()
    f = s["queue"][0]
    for role in ("shopper", "agent", "nonsense"):
        assert post(client, "/ops/api/approve", role, {"fix_id": f["id"], "expected_hash": f["payload_hash"]})["decision"] == "deny"
    assert post(client, "/ops/api/approve", "catalogue", {"fix_id": f["id"], "expected_hash": f["payload_hash"]})["outcome"] == "published"
    assert post(client, "/ops/api/rollback", "shopper", {"fix_id": f["id"]})["decision"] == "deny"
    assert post(client, "/ops/api/rollback", "catalogue", {"fix_id": f["id"]})["outcome"] == "rolled_back"


def test_try_form_refuses_bad_actions(client):
    r = post(client, "/ops/api/try", "catalogue", {"action": "set_price", "payload": {"product_id": "P1", "price": 1}})
    assert r["decision"] == "deny" and r["tier"] == 3
    r = post(client, "/ops/api/try", "agent", {"action": "propose_fix", "payload": "not a dict"})
    assert r["decision"] == "deny"
    acts = client.get("/ops/api/state").json()["actions"]
    assert acts[0]["action"] == "propose_fix" and acts[1]["action"] == "set_price"
    assert client.get("/ops").status_code == 200
