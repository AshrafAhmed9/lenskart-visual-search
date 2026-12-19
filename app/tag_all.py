"""Tag the whole catalogue with the configured vision model into a copy of the database.

  uv run python -m app.tag_all --rate-test        # 10 frames not used in the probe, then stop
  uv run python -m app.tag_all                    # every frame with a front photo; safe to stop and rerun
  uv run python -m app.tag_all --report-only

Writes data/app_tagged.db (a copy of data/app.db made on first run; app.db is only read), a progress file
next to it, and a report. Cap is a hard $2 on the traces table of the copy. Workers back off when AWS
throttles. The catalogue is never shown to the model: each call sends one photo and the schema prompt.
"""
import argparse
import json
import os
import sqlite3
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import catalog, llm as llm_mod, tagging
from app.llm import LLMError, MissingKeyError, SpendCapError

SRC = "data/app.db"
DST = "data/app_tagged.db"
CAP = 2.0
WORKERS = 8
PROBE_IDS_DB = "data/bedrock_probe.db"


def make_copy(src=SRC, dst=DST):
    if Path(dst).exists():
        return
    a, b = sqlite3.connect(f"file:{src}?mode=ro", uri=True), sqlite3.connect(dst)
    a.backup(b)
    a.close()
    b.close()


class Pacer:
    """Slows every worker when the model throttles; eases off again after clean frames."""

    def __init__(self, llm):
        self.llm, self.delay, self.seen, self.lock = llm, 0.0, 0, threading.Lock()
        self.peak = 0.0

    def before(self):
        if self.delay:
            time.sleep(self.delay)

    def after(self):
        with self.lock:
            n = getattr(self.llm, "throttled", 0)
            if n > self.seen:
                self.seen = n
                self.delay = min(20.0, max(1.0, self.delay * 2))
                self.peak = max(self.peak, self.delay)
            else:
                self.delay = self.delay * 0.8 if self.delay > 0.3 else 0.0


def done_ids(con):
    return {r[0] for r in con.execute("SELECT DISTINCT product_id FROM tags WHERE source LIKE 'vision%'")}


def run(frames, db=DST, workers=WORKERS, cap=CAP, progress=None, llm=None):
    store = tagging.Store(db)
    llm = llm or llm_mod.ensure_available(llm_mod.BedrockLLM(db, cap=cap, scope="index",
                                                                 run_id=llm_mod.INDEX_RUN_PREFIX + time.strftime("%H%M%S")))
    done = done_ids(store.con)
    todo = [p for p in frames if p["product_id"] not in done]
    for p in todo:  # drop earlier failure rows so they are retried (successful views stay cached)
        store.con.execute("DELETE FROM tags WHERE product_id=?", (p["product_id"],))
    store.con.commit()
    pacer, stats, lock, t0 = Pacer(llm), Counter(), threading.Lock(), time.monotonic()
    failures, stop = [], threading.Event()

    def write_progress():
        if progress:
            Path(progress).write_text(json.dumps({
                "total": len(frames), "already_done": len(frames) - len(todo), "this_run": dict(stats),
                "spend_usd": round(llm.spend(), 4), "seconds": round(time.monotonic() - t0, 1),
                "throttled": getattr(llm, "throttled", 0), "delay_now": round(pacer.delay, 1),
                "failures": failures[-20:]}))

    def one(p):
        if stop.is_set():
            return
        pacer.before()
        try:
            st = tagging.tag_frame(store, llm, p)["status"]
        except SpendCapError:
            stop.set()
            st = "spend_cap"
        except MissingKeyError as e:  # includes ModelUnavailable: stop, say so, no fake
            stop.set()
            st = "model_unavailable"
            failures.append({"pid": p["product_id"], "error": str(e)[:160]})
        except (LLMError, OSError) as e:
            st = "error"
            failures.append({"pid": p["product_id"], "error": type(e).__name__})
        if st in ("model_failed", "no_photos"):
            failures.append({"pid": p["product_id"], "error": st})
        pacer.after()
        with lock:
            stats[st] += 1
            if sum(stats.values()) % 10 == 0:
                write_progress()

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    write_progress()
    return {"requested": len(frames), "skipped_already_done": len(frames) - len(todo), "status": dict(stats),
            "spend_usd": round(llm.spend(), 4), "seconds": round(time.monotonic() - t0, 1),
            "throttled": getattr(llm, "throttled", 0), "peak_delay_s": pacer.peak, "failures": failures}


def _spread(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = lambda f: round(xs[min(len(xs) - 1, int(f * len(xs)))], 2)  # noqa: E731
    return {"p10": q(.1), "p50": q(.5), "p90": q(.9), "mean": round(statistics.mean(xs), 2)}


def report(db=DST, frames_total=None, extra=None):
    con = sqlite3.connect(db)
    n = len(done_ids(con))
    per = {}
    for t in tagging.TRAITS:
        rows = con.execute("SELECT confidence,needs_review,value FROM tags WHERE trait=? AND source LIKE 'vision%'",
                           (t,)).fetchall()
        has = [r for r in rows if r[2] not in (None, "")]
        per[t] = {"coverage": f"{len(has)}/{n}", "confidence": _spread([r[0] for r in has]),
                  "needs_review": sum(r[1] for r in rows)}
    kinds = Counter()
    for (ev,) in con.execute("SELECT evidence FROM tags WHERE trait='transparency' AND source LIKE 'vision%'"):
        kinds[json.loads(ev).get("side_photo_kind", "frame_alone")] += 1
    not_frames = [(r[0], r[1], round(r[2], 2)) for r in con.execute(
        "SELECT product_id,value,confidence FROM tags WHERE trait='item_type' AND "
        "value IN ('lens_case','accessory','other') ORDER BY product_id")]
    cost = con.execute("SELECT COALESCE(SUM(cost_usd),0),COUNT(*) FROM traces").fetchone()
    lat = sorted(r[0] for r in con.execute("SELECT latency_ms FROM traces WHERE status='ok'"))
    bad = Counter(r[0] for r in con.execute("SELECT status FROM traces WHERE status!='ok'"))
    out = {"frames_tagged": n, "of": frames_total, "traits": per, "side_photo_kinds": dict(kinds),
           "catalogue_errors_not_eyewear": not_frames, "cost_usd": round(cost[0], 4), "model_calls": cost[1],
           "latency_ms_p50": lat[len(lat) // 2] if lat else None,
           "latency_ms_p95": lat[int(len(lat) * .95) - 1] if lat else None, "call_errors": dict(bad), **(extra or {})}
    Path(db.replace(".db", ".report.json")).write_text(json.dumps(out, indent=1))
    return out


def frames_with_front(db=SRC):
    return [p for p in catalog.load_products(db) if p["front_path"] and os.path.exists(p["front_path"])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate-test", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args(argv)
    frames = frames_with_front()
    if a.report_only:
        print(json.dumps(report(frames_total=len(frames)), indent=1))
        return 0
    make_copy()
    if a.rate_test:
        used = {r[0] for r in sqlite3.connect(PROBE_IDS_DB).execute("SELECT DISTINCT product_id FROM views")}
        frames = [p for p in frames if p["product_id"] not in used][:10]
    try:
        res = run(frames, workers=a.workers, progress=DST.replace(".db", ".progress.json"))
    except MissingKeyError as e:
        print("MODEL UNAVAILABLE:", e, file=sys.stderr)
        return 3
    out = report(frames_total=len(frames), extra={"run": res})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
