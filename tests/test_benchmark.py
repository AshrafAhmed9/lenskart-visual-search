import json
import sqlite3
import time

from eval import benchmark
from tests.test_search import make_db


def test_benchmark_runs_on_a_tiny_db(tmp_path):
    db = make_db(tmp_path, n=30)
    qs = tmp_path / "q.jsonl"
    qs.write_text("\n".join(json.dumps({"text": t}) for t in ["black round glasses", "red cat eye", "gold metal"]))
    t = time.time()
    res = benchmark.bench_all(db, rounds=2, cold_runs=2, photos=2, synth_total=200, synth_searches=10,
                              queries=benchmark.load_queries(qs))
    assert time.time() - t < 10
    for k in ("cold_start", "warm_text_trace_on", "warm_text_trace_off", "http_search", "synthetic_load"):
        assert res[k]["failures"] == 0 and res[k]["n"] > 0, k
        assert res[k]["p50_ms"] <= res[k]["p95_ms"] <= res[k]["p99_ms"]
    assert res["synthetic_load"]["frames"] == 200
    assert "SYNTHETIC" in res["synthetic_load"]["note"]
    assert "p99" in benchmark.table(res)


def test_synthetic_copies_are_not_plain_duplicates(tmp_path):
    db = make_db(tmp_path, n=20)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE tags (product_id TEXT, trait TEXT, value TEXT, confidence REAL, source TEXT, evidence TEXT,"
                " model TEXT, image_hash TEXT, needs_review INTEGER, created_at REAL, PRIMARY KEY (product_id, trait))")
    for i in range(20):
        for tr in ("shape", "colour", "style"):
            con.execute("INSERT INTO tags VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (f"P{i:04d}", tr, f"{tr}{i % 3}", 0.9, "photo", "", "m", "h", 0, 0))
    con.commit()
    con.close()
    assert benchmark.make_synthetic(db, 100) == 100
    con = sqlite3.connect(db)
    changed = 0
    for n in range(80):
        orig = f"P{n % 20:04d}"
        a = dict(con.execute("SELECT trait,value FROM tags WHERE product_id=?", (orig,)).fetchall())
        b = dict(con.execute("SELECT trait,value FROM tags WHERE product_id=?", (f"SYNTH-{n:06d}",)).fetchall())
        changed += a != b
    assert changed > 40
