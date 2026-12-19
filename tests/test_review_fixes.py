import json
import sqlite3

import pytest

from app import actions
from tests.test_actions import con, fake_guard, fix  # noqa: F401  (fixtures)


def test_two_edge_publish_failure_leaves_nothing(con):
    con.execute("INSERT INTO fixes (product_id,field,old_value,new_value,status,tier) VALUES "
                "('P1','shape','round','square','staged',1)")
    con.execute("ALTER TABLE regression_cases RENAME TO rc_gone")  # last write of the publish fails
    con.commit()
    f = {"id": 1, "product_id": "P1", "field": "shape", "new_value": "square",
         "weights": json.dumps({"round": 0.5, "square": 0.5})}
    with pytest.raises(sqlite3.Error):
        actions._publish(con, f, "t")
    assert con.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == 0
    assert con.execute("SELECT status FROM fixes WHERE id=1").fetchone()[0] == "staged"


def test_crashed_check_blocks_publish(con):
    def boom(c):
        raise RuntimeError("check broke")
    actions.HOOKS.append(boom)  # crashes before and after staging, so it never "newly fails"
    try:
        r = actions.propose_fix(con, "agent", fix(), "r1", fake_guard())
        assert r["outcome"] == "blocked_by_staging"
        assert actions.current_value(con, "P1", "colour") != "purple"
    finally:
        actions.HOOKS.remove(boom)


def _set_hashes(con, hashes):
    e = json.loads(con.execute("SELECT evidence FROM tags WHERE product_id='P3' AND trait='colour'").fetchone()[0])
    if hashes is None:
        e.pop("image_hashes", None)
    else:
        e["image_hashes"] = hashes
    con.execute("UPDATE tags SET evidence=? WHERE product_id='P3' AND trait='colour'", (json.dumps(e),))
    con.commit()


def test_unhashed_legacy_tags_go_to_queue(con):
    _set_hashes(con, None)
    r = actions.propose_fix(con, "agent", fix("P3", "colour", "green"), "r1", fake_guard())
    assert r["outcome"] == "queued" and r["tier"] == 2


def test_identical_photos_are_one_vote(con):
    _set_hashes(con, {"front": "same", "side": "same"})
    r = actions.propose_fix(con, "agent", fix("P3", "colour", "green"), "r1", fake_guard())
    assert r["outcome"] == "queued"


def test_distinct_hashes_still_publish(con):
    r = actions.propose_fix(con, "agent", fix("P3", "colour", "green"), "r1", fake_guard())
    assert r["outcome"] == "published"


# ---- prescriptions: conflict and redaction (these use the search fixtures) ----
import importlib  # noqa: E402
import sqlite3 as _sq  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from tests.test_search import eng, make_db  # noqa: E402,F401


def test_text_and_form_prescription_conflict_asks(eng):
    r = eng.search("black frames right SPH -2", rx={"right": {"sph": -7}}, trace_on=False)
    assert r["clarify"] and "-7" in r["clarify"] and "-2" in r["clarify"] and r["results"] == []
    ok = eng.search("black frames right SPH -2", rx={"right": {"sph": -2}}, trace_on=False)
    assert not ok["clarify"]


def _give_stored_rx(db):
    c = _sq.connect(db)
    c.execute("UPDATE customers SET sph_right='-5', sph_left='-5' WHERE customer_id='SYN-C1'")
    c.commit()
    c.close()


def test_signed_out_shopper_id_does_not_load_stored_rx(eng):
    _give_stored_rx(eng.db_path)
    out = eng.search("black frames", shopper_id="SYN-C1", trace_on=False)
    assert out["rx"] is None
    signed = eng.search("black frames", shopper_id="SYN-C1", trace_on=False, signed_in=True)
    assert signed["rx"]


def test_trace_hides_rx_and_text_when_signed_out(tmp_path, monkeypatch):
    db = make_db(tmp_path)
    _give_stored_rx(db)
    monkeypatch.setenv("APP_DB", db)
    monkeypatch.setenv("LABELS_PATH", str(tmp_path / "l.jsonl"))
    import app.main as m
    m = importlib.reload(m)
    c = TestClient(m.app)
    r = c.post("/api/search", json={"text": "black frames right SPH -3", "shopper_id": "SYN-C1"}).json()
    assert r["rx"] is not None and "-5" not in str(r["rx"])  # typed rx only
    body = c.get(f"/api/trace/{r['run_id']}").text
    assert "SPH -3" not in body and '"sph"' not in body


def test_blend_phrase_replaces_plain_shape_conditions():
    from app import parse
    p = parse.parse("somewhere between round and square, soft squared round frames")
    assert not [c for c in p["must"] if c["field"] == "shape"]
    assert [c for c in p["prefer"] if c["field"] == "shape" and c.get("weights")]


def test_q11_returns_results(eng):
    r = eng.search("somewhere between round and square, soft squared round frames", trace_on=False)
    assert r["results"]


def test_evidence_verifier_drops_frame_whose_raw_views_contradict_merged_tag(tmp_path, monkeypatch):
    from app import trace, verify
    from app.search import Engine
    db = make_db(tmp_path)
    c = _sq.connect(db)
    c.execute("CREATE TABLE IF NOT EXISTS tags (product_id, trait, value, confidence, source, evidence, model, "
              "image_hash, needs_review, created_at)")
    ev = {"front": {"value": "black", "confidence": 0.9}, "side": {"value": "black", "confidence": 0.9},
          "rule": "views_agree", "image_hashes": {"front": "a", "side": "b"}}
    # P0000 is a black frame in the catalogue; the merged tag wrongly says red
    c.execute("INSERT INTO tags VALUES ('P0000','colour','red',0.95,'vision_two_view',?, 'm','h',0,0)", (json.dumps(ev),))
    c.commit()
    c.close()
    e = Engine(db)
    r = e.search("red frames", trace_on=True)
    assert "P0000" not in [x["product_id"] for x in r["results"]]
    assert any(d[0] == "P0000" for d in r["verify_dropped"])
    con = _sq.connect(db)
    steps = [s for s in trace.get_run(con, r["run_id"])["steps"] if s["name"] == "verify_evidence"]
    bad = [s for s in steps if s["inputs"]["frame"] == "P0000"]
    assert bad and bad[0]["output"]["verdict"] == "contradicts" and bad[0]["output"]["evidence"]
    run = trace.get_run(con, r["run_id"])
    assert run["total_latency_ms"] >= max(s["latency_ms"] for s in run["steps"] if s["name"] != "request_total")
    # and without the check the wrong tag really would reach the shopper
    monkeypatch.setattr(verify, "evidence_filter", lambda con_, kept, must, n=3, on_verdict=None: (kept, []))
    r2 = Engine(db).search("red frames", trace_on=False)
    assert "P0000" in [x["product_id"] for x in r2["results"]]
