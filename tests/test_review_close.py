import hashlib
import json
import sqlite3
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import actions, deadends, demo_loop, ops, tagging
from app.fakes import FakeGuard
from tests.test_deadends import make_db, rows

FRAME = demo_loop.REVIEW_FRAME


def queued(tmp_path, size="medium", pid=FRAME):
    db = make_db(tmp_path, [("F0", "Pink A", "pink", "round"), (pid, "Pink B", "pink", "round")])
    with sqlite3.connect(db) as con:
        actions.init(con)
        con.executescript(tagging.SCHEMA_DDL)
        con.execute("UPDATE products SET size_group=?, size=? WHERE product_id=?", (size, size, pid))
        for product, pastel in (("F0", "0.9"), (pid, "0.42")):
            con.execute("INSERT INTO tags VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (product, "pastel", pastel, 0.76, "vision_two_view", "{}", "m", "h", 1, 0))
        query = "pastel pink glasses"
        must = [{"field": "pastel", "values": ["yes"]}, {"field": "colour", "values": ["pink"]}]
        de = deadends.record(con, "q08", query, must, [], [], "thin",
                             request={"text": query, "size": "medium", "shopper_id": "s1"})
        con.execute("UPDATE dead_ends SET status='not_recovered', before=?, after=? WHERE id=?",
                    ('{"count":1}', '{"count":1}', de))
        result = actions.propose_fix(con, "agent", {"product_id": pid, "field": "pastel", "new_value": 0.8},
                                     "repair", FakeGuard(), source=f"dead_end:{de}")
        assert (result["outcome"], result["tier"]) == ("queued", 2)
        fix = actions._fix(con, result["fix_id"])
    return db, {"fix_id": fix["id"], "expected_hash": fix["payload_hash"]}


@pytest.mark.parametrize("size,expected,status", [("medium", 2, "fixed"), ("small", 1, "not_recovered")])
def test_pin_review_replays_whole_request(tmp_path, monkeypatch, size, expected, status):
    db, body = queued(tmp_path, size)
    monkeypatch.setattr(ops, "DB_PATH", db)
    monkeypatch.setenv("REVIEWER_PIN", "review-test")
    app = FastAPI()
    app.include_router(ops.router)
    client = TestClient(app)
    body["reviewer_session"] = "forged"
    assert client.post("/ops/api/approve", json=body).json()["decision"] == "deny"
    assert client.post("/ops/api/login", json={"pin": "review-test"}).is_success
    token = client.cookies[ops.COOKIE].strip('"')
    started = time.time()
    result = client.post("/ops/api/approve", json=body).json()
    assert result["outcome"] == "published"
    review = result["review"]
    assert (review["before"]["count"], review["after"]["count"], review["status"]) == (1, expected, status)
    assert rows(db, "SELECT status,json_extract(after,'$.replay.exact_count') FROM dead_ends") == [(status, expected)]
    session = "ops-" + hashlib.sha256(token.encode()).hexdigest()[:20]
    assert rows(db, "SELECT decided_by FROM fixes") == [(session,)]
    ts, payload = rows(db, "SELECT ts,payload FROM actions WHERE action='publish_fix' AND outcome='published'")[0]
    assert started <= ts <= time.time()
    assert json.loads(payload)["reviewer_session"] == session and token not in payload
    cases = rows(db, "SELECT id,product_id,fix_id,status,last_result,last_run,conditions FROM search_cases")
    if expected == 1:
        # The new pastel frame matches the words but fails the stored size control.
        assert cases == review["cases"] == []
        return
    (cid, pid, fid, state, passed, ran, conditions), = cases
    assert (pid, fid, state, passed) == (FRAME, body["fix_id"], "active", 1)
    assert ran >= started and json.loads(conditions)["request"]["size"] == "medium"
    assert review["cases"] == [{"case_id": cid, "product_id": FRAME, "passed": True}]
    with sqlite3.connect(db) as con:
        before = deadends.fingerprint(con)
        ok, bad, _ = actions.stage_and_check(con, {"product_id": FRAME, "field": "pastel", "new_value": "0.2"},
                                            "staging")
        assert not ok and f"case:search:{cid}" in bad
        assert deadends.fingerprint(con) == before


def test_review_cli(tmp_path, capsys):
    db, body = queued(tmp_path)
    args = ["--review-close", "--db", db]
    assert demo_loop.main(args + ["--approve", "999"]) == 1
    assert rows(db, "SELECT status FROM fixes") == [("queued",)]
    assert demo_loop.main(args + ["--approve", str(body["fix_id"])]) == 0
    out = capsys.readouterr().out
    assert "1 -> 2" in out and "case:search:1 passed=True" in out
    assert "staging REJECT" in out and "unchanged" in out


def test_review_cli_never_substitutes_another_frame(tmp_path, capsys):
    db, body = queued(tmp_path, pid="F1")
    assert demo_loop.main(["--review-close", "--db", db, "--approve", str(body["fix_id"])]) == 1
    assert "No queued tier-2 pastel fix" in capsys.readouterr().out
    assert rows(db, "SELECT status FROM fixes") == [("queued",)]


def test_case_storage_failure_leaves_approval_queued(tmp_path):
    db, body = queued(tmp_path)
    with sqlite3.connect(db) as con:
        con.execute("CREATE TRIGGER fail_case BEFORE INSERT ON search_cases "
                    "BEGIN SELECT RAISE(ABORT, 'case storage failed'); END")
        before = deadends.fingerprint(con)
        with pytest.raises(sqlite3.IntegrityError, match="case storage failed"):
            actions.approve_fix(con, "catalogue", **body, run_id="review")
        assert deadends.fingerprint(con) == before
        assert con.execute("SELECT status,decided_by FROM fixes").fetchone() == ("queued", None)
        assert con.execute("SELECT status FROM dead_ends").fetchone() == ("not_recovered",)
