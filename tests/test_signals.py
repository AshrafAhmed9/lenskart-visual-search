import json
import sqlite3

from fastapi.testclient import TestClient

from app import main, signals
from app.parse import parse


def result(run_id, must, ids=("F1", "F2"), **extra):
    return {"run_id": run_id, "parsed": {"must": must, "avoid": []}, "results": [{"product_id": p} for p in ids],
            "exact_count": len(ids), "no_match": False, "unavailable": [], **extra}


PINK = [{"field": "colour", "values": ["pink"]}]
PASTEL_PINK = [{"field": "pastel", "values": ["yes"]}, {"field": "colour", "values": ["pink"]}]


def test_visual_tightening_returns_safe_hint_and_reviewer_pair(tmp_path):
    db = str(tmp_path / "signals.db")
    assert signals.observe_search(db, "shopper-1", result("r1", PINK)) is None
    hint = signals.observe_search(db, "shopper-1", result("r2", PASTEL_PINK, ids=("F1", "F2", "F3")))
    assert hint and hint["overlap"] == 0.6667
    assert "pastel" in hint["reason"] and "colour=pink" in hint["reason"]
    assert "previous_run_id" not in hint
    items = signals.control_items(db)["items"]
    assert items == [{"reason": hint["reason"], "previous_run_id": "r1", "run_id": "r2",
                      "previous": "colour=pink", "current": "colour=pink, pastel=yes", "overlap": 0.6667,
                      "shoppers": 1, "priority": "low"}]
    con = sqlite3.connect(db)
    rows = con.execute("select shopper_hash,traits,summary,top_ids from behavior_searches order by run_id").fetchall()
    con.close()
    assert all("shopper-1" not in str(row) for row in rows)
    assert "I want pastel pink glasses" not in str(rows)


def test_refresh_unrelated_like_clarification_degraded_and_anonymous_are_ignored(tmp_path):
    db = str(tmp_path / "negative.db")
    signals.observe_search(db, "s1", result("r1", PINK))
    assert signals.observe_search(db, "s2", result("r2", PASTEL_PINK)) is None  # different shopper
    assert signals.observe_search(db, "s1", result("r3", PINK)) is None  # refresh
    assert signals.observe_search(db, "s1", result("r4", [{"field": "colour", "values": ["blue"]}])) is None
    assert signals.observe_search(db, "s1", result("r5", PASTEL_PINK, clarify={"question": "which shade?"})) is None
    signals.observe_search(db, "s1", result("r8", PINK))
    assert signals.observe_search(db, "s1", result("r9", [{"field": "brand", "values": ["rayban"]}])) is None
    assert signals.observe_search(db, "s1", result("r10", PASTEL_PINK)) is None  # unrelated search broke the chain
    assert signals.observe_search(db, "s1", result("r6", PASTEL_PINK, degraded=True, exact_count=0, no_match=True)) is None
    assert signals.observe_search(db, None, result("r7", PASTEL_PINK)) is None
    assert signals.control_items(db)["items"] == []


def test_successful_deterministic_lexicon_result_can_signal(tmp_path):
    db = str(tmp_path / "lexicon.db")
    signals.observe_search(db, "s1", result("r1", PINK, degraded=True))
    hint = signals.observe_search(db, "s1", result("r2", PASTEL_PINK, degraded=True))
    assert hint is not None


def test_real_texts_parse_as_tightening_visual_conditions():
    broad = parse("pink glasses", use_cache=False)
    tight = parse("pastel pink glasses", use_cache=False)
    assert broad["source"] == tight["source"] == "lexicon"
    assert set(signals._traits(tight)) > set(signals._traits(broad))
    assert set(signals._traits(broad)) & set(signals._traits(tight))


def test_like_silences_refinement_and_overlap_floor_filters_noise(tmp_path):
    db = str(tmp_path / "like.db")
    signals.observe_search(db, "s1", result("r1", PINK))
    signals.observe_feedback(db, "s1", "r1", "F1", "like")
    assert signals.observe_search(db, "s1", result("r2", PASTEL_PINK)) is None
    db2 = str(tmp_path / "overlap.db")
    signals.observe_search(db2, "s1", result("r1", PINK, ids=("F1", "F2", "F3", "F4")))
    assert signals.observe_search(db2, "s1", result("r2", PASTEL_PINK, ids=("F9", "F8", "F7", "F6"))) is None
    assert signals.control_items(db2)["items"] == []


def test_feedback_requires_actual_shown_item_deduplicates_and_groups_shoppers(tmp_path):
    db = str(tmp_path / "feedback.db")
    signals.observe_search(db, "a", result("a1", PINK))
    signals.observe_feedback(db, "a", "a1", "F9", "wrong")  # not shown
    signals.observe_feedback(db, "other", "a1", "F1", "wrong")  # different shopper
    signals.observe_feedback(db, "a", "a1", "F1", "wrong")
    signals.observe_feedback(db, "a", "a1", "F1", "wrong")  # duplicate
    assert signals.control_items(db)["items"] == []  # one report is weak
    signals.observe_search(db, "b", result("b1", PINK))
    signals.observe_feedback(db, "b", "b1", "F1", "wrong")
    items = signals.control_items(db)["items"]
    assert len(items) == 1 and items[0]["shoppers"] == 2 and items[0]["priority"] == "high"
    assert items[0]["previous_run_id"] is None
    assert items[0]["reason"] == "Reported a shown result as wrong"


def test_feedback_from_expired_session_is_ignored(tmp_path):
    db = str(tmp_path / "expired.db")
    signals.observe_search(db, "s1", result("r1", PINK))
    con = sqlite3.connect(db)
    con.execute("update behavior_searches set ts=0 where run_id='r1'")
    con.commit()
    con.close()
    signals.observe_feedback(db, "s1", "r1", "F1", "wrong")
    assert signals.control_items(db)["items"] == []


def test_search_api_adds_optional_refinement_and_control_route_is_pin_gated(tmp_path, monkeypatch):
    db = str(tmp_path / "api.db")
    monkeypatch.setattr(main, "DB", db)
    monkeypatch.setenv("REVIEWER_PIN", "signals-test-pin")

    class FakeEngine:
        def __init__(self):
            self.n = 0

        def search(self, *args, **kwargs):
            self.n += 1
            return result(f"api-{self.n}", PINK if self.n == 1 else PASTEL_PINK)

    fake = FakeEngine()
    monkeypatch.setattr(main, "engine", lambda: fake)
    client = TestClient(main.app)
    first = client.post("/api/search", json={"text": "pink", "shopper_id": "s1"}).json()
    second = client.post("/api/search", json={"text": "pastel pink", "shopper_id": "s1"}).json()
    assert first["refinement"] is None
    assert second["refinement"] and "previous_run_id" not in second["refinement"]
    assert client.get("/control/api/signals").status_code == 403
    login = client.post("/ops/api/login", json={"pin": "signals-test-pin"})
    assert login.status_code == 200
    body = client.get("/control/api/signals").json()
    assert body["items"][0]["previous_run_id"] == "api-1"
    assert "s1" not in json.dumps(body)


def test_feedback_api_signal_hook_is_best_effort(tmp_path, monkeypatch):
    db = str(tmp_path / "feedback-api.db")
    monkeypatch.setattr(main, "DB", db)

    class FakeEngine:
        def feedback(self, *args):
            return {"ok": True}

        index = type("Index", (), {"pos": {"F1": 0}})()

    monkeypatch.setattr(main, "engine", lambda: FakeEngine())
    client = TestClient(main.app)
    response = client.post("/api/feedback", json={"run_id": "missing", "product_id": "F1", "kind": "reject",
                                                  "shopper_id": "s1", "note": "private note"})
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    con = sqlite3.connect(db)
    con.execute("create table if not exists behavior_searches (run_id text)")
    con.close()
