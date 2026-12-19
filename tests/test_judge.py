import importlib
import json

from fastapi.testclient import TestClient

from eval import judged


def make(tmp_path, monkeypatch):
    pool = [{"query_id": "q05", "query": "clear frames", "frames": ["A", "B", "C"]}]
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    monkeypatch.setenv("JUDGE_POOL", str(tmp_path / "pool.json"))
    monkeypatch.setenv("JUDGMENTS_PATH", str(tmp_path / "j.jsonl"))
    import app.judge as j
    importlib.reload(j)
    from fastapi import FastAPI
    a = FastAPI()
    a.include_router(j.router)
    return TestClient(a)


def test_page_hides_system_and_catalogue_and_saves_answers(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    d = c.get("/api/judge/items").json()
    assert set(d["items"][0]) == {"query_id", "query", "product_id", "answer"} and d["done"] == 0
    assert c.post("/api/judge", json={"query_id": "q05", "product_id": "A", "answer": "y"}).json()["done"] == 1
    assert c.post("/api/judge", json={"query_id": "q05", "product_id": "A", "answer": "n"}).status_code == 200
    assert c.post("/api/judge", json={"query_id": "q05", "product_id": "Z", "answer": "y"}).status_code == 422
    assert c.post("/api/judge", json={"query_id": "q05", "product_id": "B", "answer": "maybe"}).status_code == 422
    items = c.get("/api/judge/items").json()
    assert items["items"][0]["answer"] == "n" and items["done"] == 1  # the latest answer wins
    assert "text/html" in c.get("/judge").headers["content-type"]


def test_scoring_uses_hidden_key_counts_unsure_and_dead_ends():
    key = {"q1": {"systems": {}, "ranked": {"ours": ["a", "b", "c", "d", "e"], "kw": []}},
           "q2": {"systems": {}, "ranked": {"ours": ["a", "b"], "kw": ["a"]}}}
    ans = {("q1", p): "y" for p in "abcd"} | {("q1", "e"): "u", ("q2", "a"): "y", ("q2", "b"): "n"}
    r = judged.score(key, ans)
    assert r["ours"]["success"] == "1/2" and r["ours"]["precision_at_5"] == "5/7" and r["ours"]["unsure"] == 1
    assert r["kw"]["dead_end"] == "1/2" and r["kw"]["success"] == "0/2"


def test_second_round_pool_and_merged_answers(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    (tmp_path / "pool_v2.json").write_text(json.dumps([{"query_id": "q05", "query": "clear frames", "frames": ["D"]}]))
    assert [i["product_id"] for i in c.get("/api/judge/items?pool=v2").json()["items"]] == ["D"]
    assert c.post("/api/judge?pool=v2", json={"query_id": "q05", "product_id": "D", "answer": "y"}).status_code == 200
    assert c.post("/api/judge?pool=v2", json={"query_id": "q05", "product_id": "A", "answer": "y"}).status_code == 422
    assert c.get("/api/judge/items?pool=nope").status_code == 404
    assert c.get("/api/judge/items?pool=../x").status_code == 422
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps({"query_id": "q05", "product_id": "A", "answer": "n"}) + "\n")
    got = judged.latest(old, tmp_path / "j.jsonl")
    assert got == {("q05", "A"): "n", ("q05", "D"): "y"}
