import json
import sqlite3
import time

from app import actions, checks, deadends, demo_loop, graph, llm as llm_mod, rank
from app.fakes import FakeGuard, PixelVision
from app.search import Engine
from tests.test_deadends import PINK_Q, Vision, make_db, pink_frames, rows
from tests.test_tagging import view
from tests.test_actions import con  # shared SQLite fixture with P2's low-confidence photo colour tag

GOOD = {"F1": view(colour="pink", pastel=0.9), "F2": view(colour="green", pastel=0.1),
        "F3": view(colour="blue", pastel=0.2)}


def repaired(tmp_path, size=None):
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q, size=size)
    con = sqlite3.connect(db)
    res = deadends.repair(con, 1, FakeGuard(), Vision(GOOD), run_id="t-1")
    return db, con, res


# 1. cases store and replay the whole request
def test_old_case_with_only_a_query_still_loads(tmp_path):
    db = make_db(tmp_path, [("M1", "Pink medium", "pink", "round")])
    eng = Engine(db)
    old = {"id": 2, "query": "pink frames", "conditions": None, "product_id": "M1", "expect": "present"}
    assert checks.case_request(old) == {"text": "pink frames"}
    assert checks.case_request({**old, "conditions": "garbage"}) == {"text": "pink frames"}
    assert checks.case_request({**old, "conditions": json.dumps({"must": []})}) == {"text": "pink frames"}
    assert checks.evaluate_case(eng, old) is True


def test_filter_changes_the_verdict(tmp_path):
    db = make_db(tmp_path, [("S1", "Pink small", "pink", "round"), ("M1", "Pink medium", "pink", "round")])
    con = sqlite3.connect(db)
    con.execute("UPDATE products SET size_group='small', size='small' WHERE product_id='S1'")
    con.commit()
    eng = Engine(db)
    small = eng.search("pink frames", size="small")
    assert "M1" not in [c["product_id"] for c in small["results"][:10]] or small["no_match"]
    case = {"id": 1, "query": "pink frames", "product_id": "M1", "expect": "present",
            "conditions": json.dumps({"request": {"text": "pink frames", "size": "small"}})}
    assert checks.evaluate_case(eng, case) is False  # text-only replay would pass, the full request does not
    assert checks.evaluate_case(eng, {**case, "conditions": None}) is True


# 2. expected frames come from the full-request replay, and the case runs at once
def test_cases_come_from_the_replay_and_are_run_immediately(tmp_path):
    db, con, res = repaired(tmp_path)
    assert res["status"] == "fixed"
    r = rows(db, "SELECT product_id,status,last_result FROM search_cases WHERE note='dead_end:1'")
    assert r == [("F1", "active", 1)]
    assert res["cases"][0]["passed"] is True
    replay = deadends.replay(con, deadends._de(con, 1))[1]
    assert "F1" in replay["frames"]


def test_strict_candidate_outside_the_replay_gets_no_case(tmp_path):
    db, con, _ = repaired(tmp_path)
    de = deadends._de(con, 1)
    # F3 is blue: published for this dead end in theory, but it never appears in the replay of the request
    assert "F3" not in deadends.replay(con, de)[1]["frames"]
    deadends._activate_cases(con, de, [{"product_id": "F3", "fix_id": None}], ["F3"])
    assert rows(db, "SELECT COUNT(*) FROM search_cases WHERE product_id='F3'")[0][0] == 0


# 3. staging refuses a correction that contradicts an active case
def test_break_case_is_rejected_with_the_exact_assertion_and_catalogue_unchanged(tmp_path):
    db, con, _ = repaired(tmp_path)
    before = deadends.fingerprint(con)
    n_edges = con.execute("SELECT COUNT(*) FROM edges WHERE rel='corrected_to'").fetchone()[0]
    r = deadends.break_case(con, rows(db, "SELECT id FROM search_cases WHERE status='active'")[0][0])
    assert r["rejected"] is True
    assert r["frame_id"] == "F1" and f"case:search:{r['case_id']}" in r["failed_checks"]
    assert f"case {r['case_id']} failed: frame F1 expected F1 in the top 10" in r["assertion"]
    assert "got top 10" in r["assertion"]
    assert deadends.fingerprint(con) == before == r["before"] == r["after"]
    assert con.execute("SELECT COUNT(*) FROM edges WHERE rel='corrected_to'").fetchone()[0] == n_edges
    assert Engine(db).search(PINK_Q)["results"][0]["product_id"] == "F1"


def test_break_case_cli_runs_end_to_end(capsys):
    assert demo_loop.main(["--break-case"]) == 0
    out = capsys.readouterr().out
    assert "REJECTED by staging" in out and "unchanged" in out and "expected F1" in out


# 4. the worker
def add_dead_end(db, text, key, **kw):
    con = sqlite3.connect(db)
    deadends.init(con)
    cond = {"must": [{"field": "colour", "values": ["pink"]}, {"field": "pastel", "values": ["pastel"]}],
            "prefer": [], "avoid": [], "request": {"text": text, **kw}}
    con.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), time.time(), "r", text, json.dumps(cond), key, "no_match", "open"))
    con.commit()
    con.close()


def test_worker_dedups_same_normalised_request(tmp_path):
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q)
    add_dead_end(db, "Pink  pastel frames", "k2")
    add_dead_end(db, "pastel pink frames", "k3")
    res = deadends.run_once(db, llm=Vision(GOOD), guard=FakeGuard(), out=lambda *_: None)
    st = {h["id"]: h["status"] for h in res["handled"]}
    assert st[1] == "fixed" and list(st.values()).count("duplicate") == 2
    assert rows(db, "SELECT status FROM dead_ends WHERE id IN (2,3)") == [("duplicate",)] * 2


def test_worker_gives_up_after_two_retries(tmp_path):
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q)
    never = Vision({"F1": view(colour="pink", pastel=0.1), "F2": view(colour="pink", pastel=0.1),
                    "F3": view(colour="blue", pastel=0.1)})
    con = sqlite3.connect(db)
    con.execute("UPDATE dead_ends SET status='still_open' WHERE id=1")  # a repair that keeps coming back open
    con.commit()
    calls = []
    import app.deadends as d
    real = d.repair

    def stubborn(con, de_id, *a, **k):
        calls.append(de_id)
        con.execute("UPDATE dead_ends SET status='still_open' WHERE id=?", (de_id,))
        con.commit()
        return {"id": de_id, "status": "still_open"}
    d.repair = stubborn
    try:
        for _ in range(5):
            deadends.run_once(db, llm=never, guard=FakeGuard(), out=lambda *_: None)
    finally:
        d.repair = real
    assert len(calls) == 3  # first try plus 2 retries
    assert rows(db, "SELECT status,attempts FROM dead_ends WHERE id=1") == [("retries_exhausted", 3)]


def test_budget_exhausted_stops_the_worker_and_search_still_works(tmp_path):
    db = pink_frames(tmp_path)
    eng = Engine(db)
    eng.search(PINK_Q)
    con = sqlite3.connect(db)
    con.execute(llm_mod.TRACES_SQL)
    con.execute("INSERT INTO traces (run_id,step,cost_usd,ts) VALUES ('dead-end-9-x','tag',1.2,?)", (time.time(),))
    con.commit()
    con.close()
    v = Vision(GOOD)
    res = deadends.run_once(db, llm=v, guard=FakeGuard(), out=lambda *_: None)
    assert res["stopped"] == "budget_exhausted" and res["handled"] == [] and v.calls == 0
    assert rows(db, "SELECT event FROM repair_events") == [("budget_exhausted",)]
    assert rows(db, "SELECT status,attempts FROM dead_ends WHERE id=1") == [("open", 0)]
    r = eng.search("pink frames")
    assert r["results"] and r["results"][0]["product_id"] in ("F1", "F2")  # search is unaffected
    assert deadends.run_once(db, llm=v, guard=FakeGuard(), budget=5.0, out=lambda *_: None)["stopped"] is None


def test_default_budget_is_one_dollar():
    assert llm_mod.REPAIR_DAILY_BUDGET_USD == 1.0


def test_photo_near_miss_is_rechecked_but_confident_mismatch_is_not(con):
    # P2 has a catalogue colour of black and an uncertain photo tag of blue.
    must = [{"field": "colour", "values": ["blue"]}]
    ix = rank.Index(con)
    fresh, _, _ = deadends.pick_candidates(con, ix, must, [], "blue frames")
    assert "P2" in [ix.ids[i] for i in fresh]
    deadends.init(con)
    con.execute("INSERT INTO tag_candidates (product_id,trait,value,confidence,source,evidence,model,image_hash,"
                "needs_review,created_at,simulated) VALUES ('P2','colour','green',0.95,'vision_two_view','{}','m','h',0,0,1)")
    con.commit()
    fresh, examined, _ = deadends.pick_candidates(con, ix, must, [], "blue frames")
    assert "P2" not in [ix.ids[i] for i in fresh]
    assert "P2" in [ix.ids[i] for i in examined]
    # A frame with no disputed photo evidence cannot bypass a hard mismatch.
    must = [{"field": "colour", "values": ["purple"]}]
    fresh, _, _ = deadends.pick_candidates(con, ix, must, [], "purple frames")
    assert "P3" not in [ix.ids[i] for i in fresh]


def test_guard_repair_reserve_blocks_call_before_spend(tmp_path):
    from app.guard import Guard
    db = str(tmp_path / "guard-budget.db")
    con = sqlite3.connect(db)
    con.execute(llm_mod.TRACES_SQL)
    con.execute("INSERT INTO traces (run_id,step,cost_usd,ts) VALUES ('dead-end-prev','tag',0.02,?)", (time.time(),))
    con.commit()
    con.close()
    calls = []
    g = Guard(db_path=db, run_id="dead-end-next", post=lambda p: calls.append(p))
    assert g.repair_budget == 1.0
    g.repair_budget = 0.05
    result = g.check({"field": "colour"}, {})
    assert result["available"] is False and "budget reserve" in result["reason"]
    assert calls == []


def test_uncertain_shape_is_a_blend_recheck_candidate_and_proposal(con):
    # A low confidence photo shape is currently represented as photo_alt, so
    # the blend condition is unknown and must still get one blind recheck.
    con.execute("INSERT INTO tags VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("P2", "shape", "rectangle", 0.68, "vision_two_view", "{}", "m", "h", 1, 0))
    con.commit()
    must = [{"field": "shape_blend", "values": ["round", "square"]}]
    ix = rank.Index(con)
    fresh, _, _ = deadends.pick_candidates(con, ix, must, [], "round square blend")
    assert "P2" in [ix.ids[i] for i in fresh]
    deadends.init(con)
    con.execute("INSERT INTO tag_candidates (product_id,trait,value,confidence,source,evidence,model,image_hash,"
                "needs_review,created_at,simulated) VALUES ('P2','shape','round',0.9,'vision_two_view',?, 'm','h',0,0,0)",
                ('{"merged_weights":{"round":0.6,"square":0.4}}',))
    con.commit()
    proposal = deadends.proposals(con, "P2", {"shape"}, True)
    assert proposal == [{"product_id": "P2", "field": "shape", "new_value": "round",
                         "weights": {"round": 0.6, "square": 0.4}}]


def test_pastel_score_change_crossing_threshold_is_proposed(con):
    graph.add_edge(con, "frame:P2", "corrected_to", graph.trait_node("pastel", 0.4), source="prior-fix")
    deadends.init(con)
    con.execute("INSERT INTO tag_candidates (product_id,trait,value,confidence,source,evidence,model,image_hash,"
                "needs_review,created_at,simulated) VALUES ('P2','pastel','0.65',0.9,'vision+pixels','{}','m','h',0,0,0)")
    con.commit()
    assert deadends.proposals(con, "P2", {"pastel"}, False) == [
        {"product_id": "P2", "field": "pastel", "new_value": 0.65}]


def test_tagger_repair_reserve_blocks_call_before_spend(tmp_path):
    db = str(tmp_path / "tagger-budget.db")
    con = sqlite3.connect(db)
    con.execute(llm_mod.TRACES_SQL)
    con.execute("INSERT INTO traces (run_id,step,cost_usd,ts) VALUES ('dead-end-prev','tag',0.02,?)", (time.time(),))
    con.commit()
    con.close()
    calls = []
    model = llm_mod.LLM(db_path=db, run_id="dead-end-next", post=lambda payload: calls.append(payload))
    model.repair_budget = 0.05
    try:
        model.call_json("tag", "claude-haiku-5-5", "system", "request", [], {}, max_output_tokens=10)
        assert False, "call should stop at the repair budget reserve"
    except llm_mod.SpendCapError:
        pass
    assert calls == []


def test_fake_model_refused_on_a_db_without_demo_marker(tmp_path):
    db = pink_frames(tmp_path)
    Engine(db).search(PINK_Q)
    con = sqlite3.connect(db)
    con.execute("DELETE FROM demo_marker")
    con.commit()
    con.close()
    res = deadends.run_once(db, llm=PixelVision(), guard=FakeGuard(), out=lambda *_: None)
    assert res["stopped"] == "refused" and res["handled"] == []
    assert rows(db, "SELECT COUNT(*) FROM fixes")[0][0] == 0 and rows(db, "SELECT event FROM repair_events") == [("refused",)]
