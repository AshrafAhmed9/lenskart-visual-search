import sqlite3
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import actions, catalog, ops

PIN = "483920-test"


def build_db(tmp_path):
    db = str(tmp_path / "o.db")
    c = sqlite3.connect(db)
    c.executescript(catalog.SCHEMA)
    c.execute("INSERT INTO products (product_id,name,color,shape,rim) VALUES ('P1','F','black','round','full rim')")
    c.execute("INSERT INTO products (product_id,name,color,shape,rim) VALUES ('P2','G','black','round','full rim')")
    c.execute("CREATE TABLE tags (product_id, trait, value, confidence, source, evidence, model, image_hash, "
              "needs_review, created_at)")
    c.commit()
    actions.init(c)
    actions.propose_fix(c, "shopper", {"product_id": "P1", "field": "colour", "new_value": "red"}, "r0")
    c.close()
    return db


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ops, "DB_PATH", build_db(tmp_path))
    monkeypatch.setenv("REVIEWER_PIN", PIN)
    ops._fails.clear()
    app = FastAPI()
    app.include_router(ops.router)
    return TestClient(app)


def post(c, path, body=None, **kw):
    return c.post(path, json=body or {}, **kw)


def queued(c):
    """Read the queue as a signed-in reviewer on a separate client, so the caller's own cookies stay untouched."""
    r = TestClient(c.app)
    r.cookies.set(ops.COOKIE, ops.make_session(ttl=60))
    return r.get("/ops/api/state").json()["queue"][0]


def approve_body(c):
    f = queued(c)
    return {"fix_id": f["id"], "expected_hash": f["payload_hash"]}


def test_forged_role_header_does_nothing(client):
    body = approve_body(client)
    for h in ({"X-Demo-Role": "catalogue"}, {"X-Role": "catalogue"}, {"Authorization": "Bearer catalogue"}):
        r = post(client, "/ops/api/approve", body, headers=h).json()
        assert r["decision"] == "deny"
    assert client.get("/ops/api/state", headers={"X-Demo-Role": "catalogue"}).json()["role"] == "shopper"


def test_forged_and_tampered_cookies_are_refused(client):
    body = approve_body(client)
    good = ops.make_session()
    for bad in ("catalogue", "x.y", good[:-3] + "AAA", ops.make_session().replace("=", "")[::-1]):
        client.cookies.set(ops.COOKIE, bad)
        assert post(client, "/ops/api/approve", body).json()["decision"] == "deny"
    # a cookie signed with some other key is refused too
    other = ops.base64.urlsafe_b64encode(("%d.abcd.%s" % (time.time() + 999, "0" * 64)).encode()).decode()
    client.cookies.set(ops.COOKIE, other)
    assert client.get("/ops/api/state").json()["role"] == "shopper"


def test_wrong_pin_then_limit_then_right_pin_after_window(client):
    for _ in range(ops.MAX_FAILS):
        assert post(client, "/ops/api/login", {"pin": "nope"}).status_code == 401
    r = post(client, "/ops/api/login", {"pin": PIN})
    assert r.status_code == 429 and "Retry-After" in r.headers  # even the right PIN waits while throttled
    assert client.get("/ops/api/state").json()["role"] == "shopper"
    ops._fails.clear()
    assert post(client, "/ops/api/login", {"pin": PIN}).status_code == 200


def test_login_gives_httponly_cookie_and_reviewer_can_approve_and_roll_back(client):
    r = post(client, "/ops/api/login", {"pin": PIN})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    assert PIN not in r.text and PIN not in r.headers["set-cookie"]
    body = approve_body(client)
    assert post(client, "/ops/api/approve", body).json()["outcome"] == "published"
    assert post(client, "/ops/api/rollback", {"fix_id": body["fix_id"]}).json()["outcome"] == "rolled_back"
    post(client, "/ops/api/logout")
    assert client.get("/ops/api/state").json()["role"] == "shopper"


def test_expired_session_is_refused(client):
    body = approve_body(client)
    client.cookies.set(ops.COOKIE, ops.make_session(ttl=-5))
    assert post(client, "/ops/api/approve", body).json()["decision"] == "deny"
    client.cookies.set(ops.COOKIE, ops.make_session(ttl=60))
    assert client.get("/ops/api/state").json()["role"] == "catalogue"


def test_changing_the_pin_signs_everyone_out(client, monkeypatch):
    client.cookies.set(ops.COOKIE, ops.make_session())
    monkeypatch.setenv("REVIEWER_PIN", "another-pin")
    assert client.get("/ops/api/state").json()["role"] == "shopper"


def test_no_pin_configured_disables_privileged_writes_and_says_so(client, monkeypatch):
    body = approve_body(client)
    monkeypatch.delenv("REVIEWER_PIN")
    client.cookies.set(ops.COOKIE, ops.make_session())  # a session minted earlier is useless without a PIN
    s = client.get("/ops/api/state").json()
    assert s["reviewer_configured"] is False and s["role"] == "shopper"
    assert post(client, "/ops/api/login", {"pin": ""}).status_code == 503
    assert post(client, "/ops/api/approve", body).json()["decision"] == "deny"
    assert post(client, "/ops/api/dead-end/run", {"id": 1}).status_code == 403
    assert "disabled" in client.get("/ops").text or "No reviewer PIN" in client.get("/ops").text


def test_try_form_refuses_bad_actions_for_everyone(client):
    post(client, "/ops/api/login", {"pin": PIN})
    r = post(client, "/ops/api/try", {"action": "set_price", "payload": {"product_id": "P1", "price": 1}}).json()
    assert r["decision"] == "deny" and r["tier"] == 3
    r = post(client, "/ops/api/try", {"action": "propose_fix", "payload": "not a dict"}).json()
    assert r["decision"] == "deny"
    acts = client.get("/ops/api/state").json()["actions"]
    assert acts[0]["action"] == "propose_fix" and acts[1]["action"] == "set_price"


def test_ops_state_on_a_brand_new_database_has_an_empty_dead_end_list(tmp_path, monkeypatch):
    db = str(tmp_path / "new.db")
    c = sqlite3.connect(db)
    c.executescript(catalog.SCHEMA)
    c.close()
    monkeypatch.setattr(ops, "DB_PATH", db)
    app = FastAPI()
    app.include_router(ops.router)
    s = TestClient(app).get("/ops/api/state").json()
    assert s["dead_ends"] == [] and s["queue"] == [] and s["open_cases"] == []


def test_dead_end_repair_button_runs_with_fake_client_and_streams_steps(client, tmp_path, monkeypatch):
    import json
    from tests.test_deadends import PINK_Q, pink_frames
    from app.search import Engine
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q)
    monkeypatch.setattr(ops, "DB_PATH", db)
    assert post(client, "/ops/api/dead-end/run", {"id": 1}).status_code == 403  # not signed in
    post(client, "/ops/api/login", {"pin": PIN})
    jid = post(client, "/ops/api/dead-end/run", {"id": 1}).json()["job"]
    for _ in range(100):
        j = client.get("/ops/api/job/" + jid).json()
        if j["state"] != "running":
            break
        time.sleep(0.1)
    assert j["state"] == "done" and "FAKE MODEL" in j["model"]
    assert [s["step"] for s in j["steps"]][0] == "search_before" and j["steps"][-1]["step"] == "verdict"
    d = client.get("/ops/api/state").json()["dead_ends"][0]
    assert d["status"] in ("fixed", "unmet_demand", "still_open") and d["before"]["count"] == 0
    json.dumps(d)


def test_repair_button_refused_on_a_real_database_and_state_reports_demo(client, tmp_path, monkeypatch):
    from tests.test_deadends import PINK_Q, pink_frames
    from app.search import Engine
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q)
    c = sqlite3.connect(db)
    c.execute("DROP TABLE demo_marker")
    c.commit()
    c.close()
    monkeypatch.setattr(ops, "DB_PATH", db)
    monkeypatch.delenv("DEAD_END_LIVE", raising=False)
    post(client, "/ops/api/login", {"pin": PIN})
    assert client.get("/ops/api/state").json()["demo"] is False
    r = post(client, "/ops/api/dead-end/run", {"id": 1})
    assert r.status_code == 409 and "model key is needed" in r.json()["error"]
    c = sqlite3.connect(db)
    assert c.execute("SELECT COUNT(*) FROM fixes").fetchone()[0] == 0
    c.close()


def test_ops_reads_the_shared_database_setting(client, monkeypatch, tmp_path):
    monkeypatch.setattr(ops, "DB_PATH", None)
    (tmp_path / "x").mkdir()
    db = build_db(tmp_path / "x")
    monkeypatch.setenv("APP_DB", db)
    assert ops._db() == db


def test_signed_out_state_and_job_status_are_redacted(client):
    s = client.get("/ops/api/state").json()
    assert s["redacted"] is True and s["queue"] == [] and s["actions"] == [] and s["published"] == []
    assert s["counts"]["queued_fixes"] == 1  # counts only
    for d in s["dead_ends"]:
        assert d["note"] is None and d["report"] is None and "conditions" not in d
    assert client.get("/ops/api/job/whatever").status_code == 403
    r = TestClient(client.app)
    r.cookies.set(ops.COOKIE, ops.make_session(ttl=60))
    assert r.get("/ops/api/state").json()["queue"]  # signed in sees the queue


def test_publish_is_one_transaction_and_rechecks_state(tmp_path):
    db = build_db(tmp_path)
    con = sqlite3.connect(db)
    fix = actions._fix(con, 1)
    assert fix["status"] == "queued"
    con.execute("ALTER TABLE regression_cases RENAME TO rc_gone")  # make the last write of the publish fail
    con.commit()
    with pytest.raises(sqlite3.Error):
        actions._publish(con, fix, "t")
    assert actions._fix(con, 1)["status"] == "queued"  # status rolled back
    assert con.execute("SELECT COUNT(*) FROM edges WHERE rel='corrected_to'").fetchone()[0] == 0  # and so were the edges
    con.execute("ALTER TABLE rc_gone RENAME TO regression_cases")
    con.commit()
    assert actions._publish(con, fix, "t") is True
    assert actions._publish(con, fix, "t") is False  # already published: not applied twice
    assert con.execute("SELECT COUNT(*) FROM edges WHERE rel='corrected_to'").fetchone()[0] == 1
