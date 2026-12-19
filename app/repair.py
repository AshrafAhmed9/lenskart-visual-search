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

from app import actions, graph, trace
from app.actions import GROUPS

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


def run_once(con, guard=None, run_id=None, include_scan=True):
    actions.init(con)
    con.executescript(DDL)
    run_id = run_id or "repair-" + trace.new_run_id()
    results, seen = [], set()
    t0 = time.monotonic()
    for fid, frun, pid, kind, note in pending_feedback(con):
        found = conflicts(con, pid) if pid and actions.product_exists(con, pid) else []
        outs = []
        for p, field, photo, cat in found:
            seen.add((p, field))
            payload = {"product_id": p, "field": field, "new_value": photo, "note": (note or "")[:500],
                       "request_id": "feedback:%s" % fid}
            outs.append(actions.propose_fix(con, "agent", payload, run_id, guard, source="feedback:%s" % fid))
        status = "no_conflict" if not found else ",".join(o["outcome"] for o in outs)
        con.execute("INSERT OR REPLACE INTO repair_seen VALUES (?,?,?)", (fid, status, time.time()))
        con.commit()
        results.append({"feedback_id": fid, "product_id": pid, "outcomes": [o["outcome"] for o in outs] or ["no_conflict"]})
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=float, default=30.0)
    a = ap.parse_args(argv)
    if not (a.once or a.watch):
        ap.error("pass --once or --watch")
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
