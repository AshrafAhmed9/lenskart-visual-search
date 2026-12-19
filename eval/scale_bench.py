"""Throughput of 1 vs 4 uvicorn processes on the 10,000-frame synthetic catalogue.

    nice -n 10 .venv/bin/python -m eval.scale_bench

Separate uvicorn processes on ports 8041-8044 (not --workers), 32 concurrent httpx clients for a fixed
duration, spread round-robin across the ports, same text queries as eval.benchmark. Tracing on, no model calls.
"""
import argparse
import asyncio
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from eval import benchmark as bm

ROOT = bm.ROOT
PORTS = (8041, 8042, 8043, 8044)


def start(db, ports, tmp, blas1=False, own_db=False):
    env = dict(os.environ, APP_DB=str(db))
    if blas1:  # one math thread per process, so processes do not fight over cores
        env.update(VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = []
    for i, p in enumerate(ports):
        if own_db:  # each process gets its own copy of the file, so SQLite writes do not contend
            mine = Path(tmp) / f"synth-{p}.db"
            shutil.copy(db, mine)
            env["APP_DB"] = str(mine)
        log = open(Path(tmp) / f"uvicorn-{p}.log", "w")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(p), "--log-level", "warning"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    return procs


def stop(procs):
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


async def warm(ports, queries):
    async with httpx.AsyncClient(timeout=120) as c:
        for p in ports:
            for _ in range(60):
                try:
                    r = await c.post(f"http://127.0.0.1:{p}/api/search", json={"text": queries[0]})
                    if r.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(1)
            else:
                raise RuntimeError(f"port {p} never came up")
            for q in queries[:5]:
                await c.post(f"http://127.0.0.1:{p}/api/search", json={"text": q})


async def drive(ports, queries, clients, seconds, seed=3):
    rnd = random.Random(seed)
    ms, bad = [], 0
    end = None

    async def client(i, c):
        nonlocal bad
        k = i
        while time.perf_counter() < end:
            port = ports[k % len(ports)]
            k += 1
            q = rnd.choice(queries)
            t = time.perf_counter()
            try:
                r = await c.post(f"http://127.0.0.1:{port}/api/search", json={"text": q})
                ok = r.status_code == 200 and not (isinstance(r.json(), dict) and r.json().get("error"))
            except Exception:
                ok = False
            if ok:
                ms.append((time.perf_counter() - t) * 1000)
            else:
                bad += 1

    limits = httpx.Limits(max_connections=clients * 2)
    async with httpx.AsyncClient(timeout=120, limits=limits) as c:
        t0 = time.perf_counter()
        end = t0 + seconds
        await asyncio.gather(*[client(i, c) for i in range(clients)])
        wall = time.perf_counter() - t0
    st = bm.stats(ms, bad, f"{clients} clients, {seconds}s, {len(ports)} process(es), tracing on")
    st["processes"] = len(ports)
    st["throughput_rps"] = round((len(ms) + bad) / wall, 1)
    return st


def listening():
    out = subprocess.run(["lsof", "-ti", f"tcp:{PORTS[0]}-{PORTS[-1]}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return out.stdout.split()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app_tagged.db")
    ap.add_argument("--clients", type=int, default=32)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--blas1", action="store_true", help="limit each server to one math thread")
    ap.add_argument("--own-db", action="store_true", help="give each process its own copy of the database")
    ap.add_argument("--total", type=int, default=10000)
    ap.add_argument("--out-dir", default=str(ROOT / "data/runs"))
    a = ap.parse_args(argv)
    queries = bm.load_queries()
    tmp = tempfile.mkdtemp(prefix="scale-")
    db = Path(tmp) / "synth.db"
    bm.copy_db(a.db, db)
    n = bm.make_synthetic(db, a.total)
    print(f"synthetic catalogue: {n} frames")
    res = {}
    for count in (1, 4):
        ports = PORTS[:count]
        procs = start(db, ports, tmp, a.blas1, a.own_db)
        try:
            asyncio.run(warm(ports, queries))
            res[f"processes_{count}"] = asyncio.run(drive(ports, queries, a.clients, a.seconds))
            print(count, res[f"processes_{count}"])
        finally:
            stop(procs)
    left = listening()
    print("left on 8041-8044:", left or "nothing")
    r1, r4 = res["processes_1"]["throughput_rps"], res["processes_4"]["throughput_rps"]
    out = {"db": a.db, "synthetic_frames": n, "note": bm.SYNTH_TAG, "blas1": a.blas1, "own_db": a.own_db, "clients": a.clients, "seconds": a.seconds,
           "ratio_4_over_1": round(r4 / r1, 2) if r1 else None, "listening_after": left, "results": res}
    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"scale-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"ratio {out['ratio_4_over_1']}x\nwrote {path}")
    return out


if __name__ == "__main__":
    main()
