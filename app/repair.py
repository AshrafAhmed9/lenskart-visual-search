"""Repair loop: turn wrong-result feedback and catalogue-vs-photo conflicts into safe fixes.

Usage: python -m app.repair --once [--db data/app.db]
       python -m app.repair --watch [--every 30]
Each candidate goes through actions.propose_fix (policy, evidence, guard, staging, publish or queue).
Shopper notes are untrusted: they are never parsed for values, only passed along as data.
Re-examining a frame reads the stored photo tags; it makes no model call.
"""
import argparse
import json
import sqlite3
import time

from app import actions, checks, config, deadends, fakes, graph, policy, trace
from app.actions import GROUPS
from app.llm import MissingKeyError

DDL = """
CREATE TABLE IF NOT EXISTS repair_seen (feedback_id INTEGER PRIMARY KEY, outcome TEXT, ts REAL);
"""
WRONG_KINDS = ("wrong_result", "wrong result", "wrong")
FIELDS = ("colour", "transparency", "pastel", "shape", "rim")
CONF = 0.8


def conflicts(con, product_id=None):
    """Confident photo tags that contradict the catalogue. -> [(pid, field, photo_value, catalogue_value)]"""
    if not actions._has(con, "tags"):
        return []
    q = ("SELECT product_id,trait,value,confidence FROM tags WHERE source!='catalogue' AND needs_review=0 "
         "AND confidence>=? AND trait IN (%s)" % ",".join("?" * len(FIELDS)))
    args = [CONF, *FIELDS]
    if product_id:
        q += " AND product_id=?"
        args.append(product_id)
    out = []
    for pid, trait, val, _ in con.execute(q, args):
        cat = actions.cat_value(con, pid, trait)
        if cat is None or val is None or cat == val or str(actions.current_value(con, pid, trait)) == str(val):
            continue
        if any(cat in g and val in g for g in GROUPS) and trait == "colour":
            continue  # near-identical colour families, not worth a fix
        out.append((pid, trait, val, cat))
    return out


def pending_feedback(con):
    trace.init(con)
    con.executescript(DDL)
    marks = ",".join("?" * len(WRONG_KINDS))
    return con.execute("SELECT id,run_id,product_id,kind,note FROM feedback WHERE kind IN (%s) AND id NOT IN "
                       "(SELECT feedback_id FROM repair_seen) ORDER BY id" % marks, WRONG_KINDS).fetchall()


def _open_search_case(con, fid, run, pid, note):
    """No tag conflict: keep the failure as an open search case, recovered from the parse step of that run."""
    if not pid or not run or not actions.product_exists(con, pid):
        return "no_conflict"
    row = con.execute("SELECT inputs,output FROM trace_steps WHERE run_id=? AND name='parse' ORDER BY id LIMIT 1",
                      (run,)).fetchone()
    try:
        query = json.loads(row[0])["text"]
        out = json.loads(row[1])
        conds = {k: out.get(k) or [] for k in ("must", "prefer", "avoid")}
    except (TypeError, ValueError, KeyError, AttributeError):
        return "no_conflict"
    if not isinstance(query, str) or not query.strip():
        return "no_conflict"
    checks.record_open_case(con, query, conds, pid, fid, run, "" if policy.find_injection(note) else note)
    return "case_open"


def run_once(con, guard=None, run_id=None, include_scan=True):
    actions.init(con)
    con.executescript(DDL)
    run_id = run_id or "repair-" + trace.new_run_id()
    results, seen = [], set()
    t0 = time.monotonic()
    for fid, frun, pid, kind, note in pending_feedback(con):
        found = conflicts(con, pid) if pid and actions.product_exists(con, pid) else []
        # A shopper note is untrusted. If it reads like instructions it is withheld (audited as such),
        # and the frame is still examined on server evidence.
        withheld = policy.find_injection(note)
        outs = []
        for p, field, photo, cat in found:
            seen.add((p, field))
            payload = {"product_id": p, "field": field, "new_value": photo, "request_id": "feedback:%s" % fid}
            if not withheld and note:
                payload["note"] = note[:500]
            outs.append(actions.propose_fix(con, "agent", payload, run_id, guard, source="feedback:%s" % fid,
                                            withheld=withheld))
        if found:
            status = ",".join(o["outcome"] for o in outs)
        else:
            status = _open_search_case(con, fid, frun, pid, note)
        con.execute("INSERT OR REPLACE INTO repair_seen VALUES (?,?,?)", (fid, status, time.time()))
        con.commit()
        results.append({"feedback_id": fid, "product_id": pid, "outcomes": [o["outcome"] for o in outs] or [status]})
    if include_scan:
        for p, field, photo, cat in conflicts(con):
            if (p, field) in seen:
                continue
            payload = {"product_id": p, "field": field, "new_value": photo}
            o = actions.propose_fix(con, "agent", payload, run_id, guard, source="scan")
            results.append({"feedback_id": None, "product_id": p, "field": field, "outcomes": [o["outcome"]]})
    trace.step(con, run_id, "repair:pass", {"include_scan": include_scan}, {"items": len(results)},
               (time.monotonic() - t0) * 1000)
    return {"run_id": run_id, "items": results}


def summary(res):
    c = {}
    for r in res["items"]:
        for o in r["outcomes"]:
            c[o] = c.get(o, 0) + 1
    return c


def run_dead_ends(db, live=False, only=None, out=print, max_frames=deadends.MAX_FRAMES):
    """Repair every open dead end (or one id). Prints each step as it happens."""
    con = sqlite3.connect(db)
    try:
        actions.init(con)
        deadends.init(con)
        ids = [only] if only else [r[0] for r in con.execute(
            "SELECT id FROM dead_ends WHERE status IN ('open','still_open') ORDER BY occurrences DESC, id")]
        results = []
        for de_id in ids:
            run_id = "dead-end-%d-%s" % (de_id, trace.new_run_id())
            llm = deadends.make_llm(db, run_id, live)
            guard = deadends.make_guard(db, run_id, live)
            out("%s dead end #%d  [%s]" % ("LIVE" if live else "FAKE MODEL", de_id,
                                           "real clients" if live else fakes.FAKE_LABEL))
            results.append(deadends.repair(con, de_id, guard, llm, run_id=run_id, max_frames=max_frames,
                                           emit=lambda step, info: out("  %-14s %s" % (step, json.dumps(info)))))
        return results
    finally:
        con.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--dead-ends", action="store_true", help="repair recorded dead-end searches")
    ap.add_argument("--live", action="store_true", help="use the real model clients (spends money)")
    ap.add_argument("--id", type=int, help="only this dead end")
    ap.add_argument("--every", type=float, default=30.0)
    a = ap.parse_args(argv)
    if a.dead_ends:
        try:
            res = run_dead_ends(a.db, a.live, a.id)
        except config.SimulatedRefused as e:
            print("Refused: %s" % e)
            return 2
        except MissingKeyError as e:
            print("Model unavailable: %s" % e)
            return 3
        print(json.dumps([{"id": r["id"], "status": r["status"]} for r in res]))
        return 0
    if not (a.once or a.watch):
        ap.error("pass --once, --watch or --dead-ends")
    while True:
        con = sqlite3.connect(a.db)
        try:
            res = run_once(con)
            print(json.dumps({"run_id": res["run_id"], "items": len(res["items"]), "outcomes": summary(res)}))
        finally:
            con.close()
        if a.once:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
