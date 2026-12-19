"""Latency benchmark for the search path. No model calls: parsing is the deterministic parser.

    uv run python -m eval.benchmark --db data/app_tagged.db

Everything runs on a temporary copy of the database, so the real one is never written to.
"""
import argparse
import asyncio
import json
import random
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "eval/queries.jsonl"
SYNTH_TAG = "SYNTHETIC (copies of real frames, tags perturbed)"


def stats(ms, failures=0, note=""):
    a = np.array(ms, float) if ms else np.array([np.nan])
    return {"n": len(ms), "failures": failures, "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2), "p99_ms": round(float(np.percentile(a, 99)), 2),
            "mean_ms": round(float(a.mean()), 2), "note": note}


def timed(fn, *args, **kw):
    """-> (ms, ok). An exception or an error payload counts as a failure."""
    t = time.perf_counter()
    try:
        r = fn(*args, **kw)
        ok = not (isinstance(r, dict) and r.get("error"))
    except Exception:
        ok = False
    return (time.perf_counter() - t) * 1000, ok


def run_many(calls):
    ms, bad = [], 0
    for fn in calls:
        d, ok = timed(fn)
        if ok:
            ms.append(d)
        else:
            bad += 1
    return ms, bad


def load_queries(path=QUERIES):
    return [json.loads(line)["text"] for line in Path(path).read_text().splitlines() if line.strip()]


def copy_db(src, dst):
    a, b = sqlite3.connect(src), sqlite3.connect(dst)
    a.backup(b)
    a.close()
    b.close()


def make_synthetic(db, total, seed=7):
    """Grow the products and tags tables in place to `total` frames by copying real frames under new ids.
    Each copy changes about a third of its tags to another value seen for that trait, and jitters the price,
    so a copy is not a plain duplicate. Returns the frame count."""
    rnd = random.Random(seed)
    con = sqlite3.connect(db)
    cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
    prods = con.execute("SELECT * FROM products").fetchall()
    tag_cols = [r[1] for r in con.execute("PRAGMA table_info(tags)")]
    tags = {}
    has_tags = con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone()
    for r in (con.execute("SELECT * FROM tags") if has_tags else []):
        tags.setdefault(r[0], []).append(list(r))
    vals = {}
    for rows in tags.values():
        for r in rows:
            vals.setdefault(r[1], set()).add(r[2])
    vals = {k: sorted(v, key=str) for k, v in vals.items()}
    have = len(prods)
    pi, ti, pc = cols.index("product_id"), (tag_cols.index("value") if has_tags else 0), cols.index("price")
    new_p, new_t = [], []
    for n in range(total - have):
        src = list(prods[n % have])
        pid = f"SYNTH-{n:06d}"
        old = src[pi]
        src[pi] = pid
        if src[pc]:
            src[pc] = round(src[pc] * rnd.uniform(0.8, 1.3), 0)
        for k in ("front_path", "side_path"):
            src[cols.index(k)] = None  # never embed or serve a synthetic frame
        new_p.append(src)
        for t in tags.get(old, []):
            t = list(t)
            t[0] = pid
            if rnd.random() < 0.33 and len(vals[t[1]]) > 1:
                t[ti] = rnd.choice([v for v in vals[t[1]] if v != t[ti]])
            new_t.append(t)
    con.executemany(f"INSERT INTO products VALUES ({','.join('?' * len(cols))})", new_p)
    if has_tags:
        con.executemany(f"INSERT INTO tags VALUES ({','.join('?' * len(tag_cols))})", new_t)
    con.commit()
    n = con.execute("SELECT count(*) FROM products").fetchone()[0]
    con.close()
    return n


def side_photos(db, count):
    from PIL import Image
    con = sqlite3.connect(db)
    paths = [r[0] for r in con.execute(
        "SELECT side_path FROM products WHERE side_path IS NOT NULL ORDER BY product_id")]
    con.close()
    out = []
    for p in paths:
        p = Path(p) if Path(p).is_absolute() else ROOT / p
        if p.is_file():
            out.append(Image.open(p).convert("RGB"))
        if len(out) == count:
            break
    return out


def bench_all(db, rounds=5, cold_runs=5, photos=20, synth_total=10000, synth_searches=200, queries=None):
    from app.search import Engine
    queries = queries or load_queries()
    tmp = Path(tempfile.mkdtemp(prefix="bench-"))
    res = {}
    try:
        work = tmp / "work.db"
        copy_db(db, work)

        # cold start: build the Engine and run one search, `cold_runs` times
        ms, bad = [], 0
        for _ in range(cold_runs):
            def cold():
                e = Engine(str(work))
                return e.search(queries[0])
            d, ok = timed(cold)
            ms.append(d) if ok else None
            bad += not ok
        res["cold_start"] = stats(ms, bad, "Engine build plus first search")
        eng = Engine(str(work))
        eng.search(queries[0])  # warm

        for on in (True, False):
            calls = [(lambda q=q: eng.search(q, trace_on=on)) for _ in range(rounds) for q in queries]
            res[f"warm_text_trace_{'on' if on else 'off'}"] = stats(*run_many(calls), f"{len(queries)} queries x {rounds} rounds")

        # photo search, frame embedding matrix already cached on disk
        from app import embed
        if embed.available():
            ims = side_photos(db, photos)
            eng.search("glasses", photo=ims[0]) if ims else None  # builds the frame matrix once, untimed
            res["photo_search"] = stats(*run_many([(lambda im=im: eng.search("", photo=im)) for im in ims]),
                                        f"{len(ims)} catalogue side photos, cached frame embeddings")
        else:
            res["photo_search"] = stats([], 0, "skipped: image model not present")

        # HTTP round trip through the real FastAPI route, on the same engine
        from fastapi.testclient import TestClient
        from app import main
        old = main._engine
        main._engine = eng
        try:
            client = TestClient(main.app)

            def post(q):
                r = client.post("/api/search", json={"text": q})
                r.raise_for_status()
                return r.json()
            res["http_search"] = stats(*run_many([(lambda q=q: post(q)) for _ in range(rounds) for q in queries]),
                                       "TestClient POST /api/search, tracing on")
        finally:
            main._engine = old

        # synthetic load
        big = tmp / "big.db"
        copy_db(db, big)
        n = make_synthetic(str(big), synth_total)
        t = time.perf_counter()
        beng = Engine(str(big))
        build_s = time.perf_counter() - t
        beng.search(queries[0])
        rnd = random.Random(1)
        qs = [rnd.choice(queries) for _ in range(synth_searches)]
        res["synthetic_load"] = stats(*run_many([(lambda q=q: beng.search(q, trace_on=False)) for q in qs]),
                                      f"{SYNTH_TAG}; {n} frames; {synth_searches} searches, tracing off; "
                                      f"index build {build_s:.1f}s")
        res["synthetic_load"]["frames"] = n
        res["synthetic_trace_on"] = stats(*run_many([(lambda q=q: beng.search(q, trace_on=True)) for q in qs]),
                                          f"{SYNTH_TAG}; {n} frames; {synth_searches} searches, tracing on")
        # Keep tiny-database smoke runs quick; the published 10k benchmark uses
        # the full 400 requests per concurrency level.
        res.update(concurrent_http(beng, queries, per_level=400 if n >= 10000 else 5))
        res["synthetic_load"]["index_build_s"] = round(build_s, 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res


def concurrent_http(eng, queries, levels=(1, 4, 16, 32), per_level=400, seed=3):
    """Drive POST /api/search through the in-process ASGI app with N concurrent clients, tracing on.
    No network, and one Python process, so this shows how the app queues requests, not how a fleet scales.
    -> {level: stats + throughput_rps}"""
    import httpx
    from app import main

    async def run(n):
        rnd = random.Random(seed)
        work = [rnd.choice(queries) for _ in range(per_level)]
        ms, bad = [], 0
        todo = iter(work)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://bench") as c:
            async def client():
                nonlocal bad
                for q in todo:
                    t = time.perf_counter()
                    try:
                        r = await c.post("/api/search", json={"text": q})
                        ok = r.status_code == 200 and not (isinstance(r.json(), dict) and r.json().get("error"))
                    except Exception:
                        ok = False
                    if ok:
                        ms.append((time.perf_counter() - t) * 1000)
                    else:
                        bad += 1
            t0 = time.perf_counter()
            await asyncio.gather(*[client() for _ in range(n)])
            wall = time.perf_counter() - t0
        return ms, bad, wall

    old, out = main._engine, {}
    main._engine = eng
    try:
        for n in levels:
            ms, bad, wall = asyncio.run(run(n))
            st = stats(ms, bad, f"{n} concurrent clients, {per_level} requests, tracing on, in-process ASGI")
            st["clients"] = n
            st["throughput_rps"] = round((len(ms) + bad) / wall, 1)
            out[f"concurrent_{n:02d}"] = st
    finally:
        main._engine = old
    return out


def table(res):
    head = f"{'measure':<24}{'n':>6}{'fail':>6}{'p50 ms':>10}{'p95 ms':>10}{'p99 ms':>10}{'req/s':>9}  note"
    lines = [head, "-" * len(head)]
    for k, v in res.items():
        lines.append(f"{k:<24}{v['n']:>6}{v['failures']:>6}{v['p50_ms']:>10}{v['p95_ms']:>10}{v['p99_ms']:>10}{v.get('throughput_rps', ''):>9}  {v['note']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app_tagged.db")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out-dir", default=str(ROOT / "data/runs"))
    a = ap.parse_args(argv)
    res = bench_all(a.db, rounds=a.rounds)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"db": a.db, "results": res}, indent=2))
    print(table(res))
    print(f"\nwrote {path}")
    return res


if __name__ == "__main__":
    main()
