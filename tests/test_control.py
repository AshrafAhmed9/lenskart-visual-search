import json
import sqlite3
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import actions, autopilot, catalog, config, control, deadends, fakes, ops

SECRET = "SECRET-NOTE-do-not-show"


def build(tmp_path, demo=True):
    db = str(tmp_path / "c.db")
    c = sqlite3.connect(db)
    c.executescript(catalog.SCHEMA)
    c.execute("INSERT INTO products (product_id,name,color,shape,rim) VALUES ('P1','F','black','round','full rim')")
    c.execute("CREATE TABLE tags (product_id, trait, value, confidence, source, evidence, model, image_hash, "
              "needs_review, created_at)")
    actions.init(c)
    if demo:
        config.mark_demo(c)
    c.commit()
    c.close()
    return db


def events(gen):
    out = []
    for chunk in gen:
        for line in chunk.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def test_stream_emits_steps_of_a_fake_repair(tmp_path, monkeypatch):
    db = build(tmp_path)
    t0 = time.time() - 1
    c = autopilot.connect(db)
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (?,?,?,?,?,?,?,?)",
              (t0, time.time(), "s1", "red frames", json.dumps({"must": [], "prefer": [], "avoid": []}), "k", "none", "open"))
    c.commit()
    c.close()

    def fake_repair(con, de_id, guard, llm, run_id=None, emit=None, **kw):
        emit("search_before", {"query": "red frames", "frames_meeting_every_condition": 0})
        emit("candidates", {"fresh": 2, "this_pass": 2, "frames": ["P1", "P2"]})
        emit("propose", {"product_id": "P1", "field": "colour", "value": "red", "outcome": "published", "tier": 1,
                         "fix_id": 7, "reason": SECRET})
        return {"id": de_id, "status": "fixed", "before": {"count": 0}, "after": {"count": 3, "replay": {"results": 3, "ids": ["P1"]}},
                "report": {"cost_usd": 0.01, "seconds": 2}}
    monkeypatch.setattr(autopilot.deadends, "repair", fake_repair)
    ap = autopilot.Autopilot(db, llm_factory=lambda d, r: fakes.PixelVision(), guard_factory=lambda d, r: fakes.FakeGuard())
    assert ap.tick() == 1
    evs = events(control.stream_events(db, since=t0 - 5, max_polls=1))
    kinds = [e["kind"] for e in evs if e["type"] == "event"]
    assert kinds[:5] == ["status", "dead_end", "search_before", "candidates", "propose"] or \
        {"dead_end", "search_before", "candidates", "propose", "replay"} <= set(kinds)
    assert SECRET not in json.dumps(evs)
    rp = [e for e in evs if e["kind"] == "replay"][0]["data"]
    assert (rp["before"], rp["after"], rp["status"]) == (0, 3, "fixed")


def test_autopilot_refuses_a_database_that_is_not_a_demo_copy(tmp_path):
    db = build(tmp_path, demo=False)
    c = sqlite3.connect(db)
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (1,%f,'s','q','{}','k','r','open')" % time.time() + "")
    c.commit()
    c.close()
    called = []
    ap = autopilot.Autopilot(db, llm_factory=lambda d, r: called.append(1), guard_factory=lambda d, r: None)
    assert ap.tick() is None
    assert not called and autopilot.STATE["status"] == "refused"


def test_budget_stop_shows_budget_reached(tmp_path, monkeypatch):
    db = build(tmp_path)
    c = sqlite3.connect(db)
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (1,%f,'s','q','{}','k','r','open')" % time.time() + "")
    c.commit()
    c.close()
    monkeypatch.setattr(autopilot.llm_mod, "budget", lambda *a, **k: {"runtime_left": 0.0})
    called = []
    ap = autopilot.Autopilot(db, llm_factory=lambda d, r: called.append(1), guard_factory=lambda d, r: None)
    assert ap.tick() is None
    assert not called and autopilot.STATE["status"] == "budget" and "budget reached" in autopilot.STATE["message"]


def test_missing_credentials_become_model_unavailable(tmp_path):
    db = build(tmp_path)
    c = sqlite3.connect(db)
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (1,%f,'s','q','{}','k','r','open')" % time.time() + "")
    c.commit()
    c.close()

    def no_model(d, r):
        raise autopilot.llm_mod.ModelUnavailable("no session")
    ap = autopilot.Autopilot(db, llm_factory=no_model, guard_factory=lambda d, r: None)
    ap.tick()
    assert autopilot.STATE["status"] == "model_unavailable" and 1 not in ap.seen


def _open_dead_end(db, query, status="open", attempts=0):
    c = autopilot.connect(db)
    deadends.init(c)
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status,attempts) "
              "VALUES (?,?,?,?,?,?,?,?,?)", (time.time(), time.time(), "s", query,
              json.dumps({"must": [], "prefer": [], "avoid": [], "request": {"text": query}}),
              query + str(time.time_ns()), "none", status, attempts))
    c.commit()
    de_id = c.execute("SELECT last_insert_rowid()").fetchone()[0]
    c.close()
    return de_id


def test_control_autopilot_enforces_attempt_and_duplicate_limits(tmp_path, monkeypatch):
    db = build(tmp_path)
    exhausted = _open_dead_end(db, "pink round frames", attempts=3)
    _open_dead_end(db, "thin gold temples", status="fixed")
    duplicate = _open_dead_end(db, "thin gold temples")
    called = []
    monkeypatch.setattr(autopilot.llm_mod, "budget", lambda *a, **k: {"runtime_left": 0.5})
    ap = autopilot.Autopilot(db, llm_factory=lambda *a: called.append("llm"), guard_factory=lambda *a: None)
    ap.tick()
    c = sqlite3.connect(db)
    statuses = dict(c.execute("SELECT id,status FROM dead_ends"))
    c.close()
    assert statuses[exhausted] == "retries_exhausted"
    assert statuses[duplicate] == "duplicate"
    assert called == []


def test_control_autopilot_stops_at_daily_repair_budget(tmp_path, monkeypatch):
    db = build(tmp_path)
    de_id = _open_dead_end(db, "pink round frames")
    called = []
    monkeypatch.setattr(autopilot.llm_mod, "budget", lambda *a, **k: {"runtime_left": 0.5})
    monkeypatch.setattr(autopilot.llm_mod, "repair_spent_today", lambda con: 1.0)
    ap = autopilot.Autopilot(db, llm_factory=lambda *a: called.append("llm"), guard_factory=lambda *a: None)
    ap.tick()
    c = sqlite3.connect(db)
    status, attempts = c.execute("SELECT status,attempts FROM dead_ends WHERE id=?", (de_id,)).fetchone()
    c.close()
    assert status == "open" and attempts == 0
    assert called == [] and autopilot.STATE["status"] == "budget"


def test_metrics_on_a_fixture(tmp_path):
    db = build(tmp_path)
    now = time.time()
    c = autopilot.connect(db)
    from app import trace
    for rid, relax, ms in (("r1", False, 10.0), ("r2", True, 30.0), ("r3", False, 50.0)):
        trace.step(c, rid, "parse", {"text": "x"}, {}, 1, 0)
        if relax:
            trace.step(c, rid, "relax", {}, {}, 1, 0, "no_match")
        trace.step(c, rid, "request_total", {}, {}, ms, 0, "done")
    c.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (?,?,?,?,?,?,?,?)",
              (now, now, "r2", "q", "{}", "k", "r", "fixed"))
    for st in ("published", "published", "queued", "blocked"):
        c.execute("INSERT INTO fixes (ts,run_id,product_id,field,new_value,status,tier) VALUES (?,?,?,?,?,?,?)",
                  (now, "x", "P1", "colour", "red", st, 1))
    c.execute("INSERT INTO edges (src,rel,dst,ts) VALUES ('frame:P1','corrected_to','trait:colour=red',?)", (now,))
    c.commit()
    m = control.metrics(c, db, now - 60)
    assert m["searches"] == 3 and m["dead_end_searches"] == 1 and m["dead_end_rate"] == 0.333
    assert m["repairs"]["fixed"] == 1 and m["fixes"] == {"published": 2, "queued": 1, "blocked": 1}
    assert m["edges_added"] == 1 and m["p50_ms"] == 30.0 and m["p95_ms"] == 50.0 and m["demo_copy"] is True
    c.close()


def test_stream_carries_no_prescription_or_note(tmp_path):
    db = build(tmp_path)
    c = sqlite3.connect(db)
    now = time.time()
    c.execute("INSERT INTO fixes (ts,run_id,product_id,field,old_value,new_value,status,tier,evidence,guard,note,reasons) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
              (now, "x", "P1", "colour", "black", "red", "queued", 2, json.dumps({"say": SECRET}),
               json.dumps({"ran": True, "allow": True, "risk": "low", "reason": "ok"}), SECRET,
               json.dumps(["2 signals agree", "shopper note withheld from the guard: " + SECRET])))
    c.execute("INSERT INTO actions (ts,run_id,role,action,payload,decision,tier,reasons,outcome) VALUES (?,?,?,?,?,?,?,?,?)",
              (now, "x", "shopper", "sign_prescription", json.dumps({"rx": "SPH -4.50", "note": SECRET}), "deny", 3,
               json.dumps(["always denied"]), "denied"))
    from app import trace
    trace.step(c, "s9", "parse", {"text": "round frames"}, {"must": [], "prefer": [], "avoid": [], "rx": {"sph": -4.5}}, 1, 0)
    c.commit()
    c.close()
    evs = events(control.stream_events(db, since=now - 5, max_polls=1))
    blob = json.dumps(evs)
    assert SECRET not in blob and "SPH" not in blob and "-4.5" not in blob
    types = {e["type"] for e in evs}
    assert {"fix", "action", "event"} <= types
    act = [e for e in evs if e["type"] == "action"][0]["data"]
    assert act["layer"] == "policy"


def test_endpoints(tmp_path, monkeypatch):
    db = build(tmp_path)
    monkeypatch.setenv("REVIEWER_PIN", "test-pin")
    monkeypatch.setattr(control, "DB_PATH", db)
    app = FastAPI()
    app.include_router(ops.router)
    app.include_router(control.router)
    cl = TestClient(app)
    assert cl.get("/control").status_code == 403
    assert cl.get("/control/compare").status_code == 403
    assert cl.get("/control/api/fixes").status_code == 403
    assert cl.post("/control/api/break", json={"kind": "set_price"}).status_code == 403
    assert cl.post("/ops/api/login", json={"pin": "test-pin"}).status_code == 200
    assert cl.get("/control").status_code == 200
    compare_page = cl.get("/control/compare")
    assert compare_page.status_code == 200 and "Three ways to find the same frames" in compare_page.text
    assert cl.get("/control/metrics").json()["searches"] == 0
    assert cl.get("/control/api/fixes").status_code == 200
    r = cl.post("/control/api/break", json={"kind": "set_price"})
    assert r.status_code == 200 and r.json()["decision"] == "deny"
    assert r.json()["catalogue_changed"]["price"] is False
    r = cl.get("/control/qr")
    assert r.status_code == 200 and "svg" in r.headers["content-type"]
    assert control.layer_of(["guard blocked: x"]) == "guard"
