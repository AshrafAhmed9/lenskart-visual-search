"""Scripted run of the whole loop on a COPY of the database, with fake model clients.

    uv run python -m app.demo_loop [--db data/app.db] [--query "pastel pink frames"]

search (dead end) -> dead end recorded -> repair (tag, propose, publish) -> same search again.
--review-close inspects a q08 copy and only publishes the explicitly selected queued fix in place.
Nothing here calls a paid model.
"""
import argparse
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from app import actions, catalog, config, deadends, fakes, repair, tagging, trace
from app.search import Engine


def show(label, r):
    print("%s  results=%d  no_match=%s  message=%r" % (label, len(r["results"]), r["no_match"], r["message"]))
    for c in r["results"][:3]:
        print("    %s  %s  claims=%s  warnings=%s" % (c["product_id"], c["name"], c["why"][:1], c["warnings"]))


def make_demo_copy(src, dst):
    """Copy a database and mark the copy as a demo. Only databases marked this way accept simulated results."""
    s = sqlite3.connect("file:%s?mode=ro" % src, uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
        config.mark_demo(d, "demo copy of %s" % Path(src).name)
    finally:
        s.close()
        d.close()
    return dst


RESET_QUERY = "translucent red cat eye frames"
RESET_TABLES = ("dead_ends", "search_cases", "fixes", "actions", "regression_cases", "tag_candidates", "traces")


def reset(src="data/app_tagged.db", dst="data/demo_live.db", query=RESET_QUERY):
    """A fresh demo copy of the tagged database with one open dead end, ready for a live repair.
    The copy is wiped of earlier dead ends, fixes and traces. Frames that match the query's catalogue fields lose
    their photo tags, so the repair has real frames to tag. Nothing here calls a model."""
    for ext in ("", "-wal", "-shm", ".candidates.db"):
        Path(dst + ext).unlink(missing_ok=True)
    make_demo_copy(src, dst)
    con = sqlite3.connect(dst)
    for t in RESET_TABLES:
        if con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone():
            con.execute("DELETE FROM %s" % t)
    con.execute("DELETE FROM edges WHERE rel='corrected_to'")
    n = con.execute("DELETE FROM tags WHERE product_id IN (SELECT product_id FROM products "
                    "WHERE color='red' AND shape='cat eye')").rowcount
    con.commit()
    con.close()
    for _ in range(4):  # also drop the tags of frames that already answer the query by photo, so it truly fails
        r = Engine(dst).search(query, trace_on=False)
        if r["no_match"] or not r["results"]:
            break
        con = sqlite3.connect(dst)
        ids = [c["product_id"] for c in r["results"]]
        n += con.execute("DELETE FROM tags WHERE product_id IN (%s)" % ",".join("?" * len(ids)), ids).rowcount
        con.commit()
        con.close()
    Engine(dst).search(query, trace_on=True)  # records the dead end
    con = sqlite3.connect(dst)
    de = con.execute("SELECT id,reason,status FROM dead_ends").fetchall()
    con.close()
    print("reset %s from %s: %d tag rows removed, dead ends: %s" % (dst, src, n, de))
    print("live repair: uv run python -m app.repair --db %s --dead-ends --live --id %d" % (dst, de[0][0]))
    return dst, de


def serve_control(db, port=8010):
    """The control room: the app on 0.0.0.0:port over a demo copy, autopilot on. Port 8000 is left alone."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, APP_DB=db, CONTROL_AUTOPILOT="1")
    print("control room: http://localhost:%d/control  (phones open the address shown on the screen)" % port)
    return subprocess.call([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", str(port)],
                           env=env)


class _Scripted:
    """Tagger stand-in for the break-case demo: answers per frame id, makes no network calls."""
    simulated = True
    label = fakes.FAKE_LABEL
    ANSWERS = {"F1": ("pink", 0.9), "F2": ("pink", 0.1), "F3": ("blue", 0.2)}

    def call_json(self, step, model, system, user_text, images, schema, schema_name="out", ref="", **kw):
        colour, pastel = self.ANSWERS[ref]
        d = {t: {"value": tagging.ENUMS[t][0], "confidence": 0.8} for t in tagging.CATEGORICAL}
        d["colour"] = {"value": colour, "confidence": 0.8}
        d["pastel"] = {"value": pastel, "confidence": 0.8}
        d["shape"] = {"weights": {s: float(s == "round") for s in tagging.SHAPES}, "confidence": 0.8}
        return d

    def spend(self):
        return 0.0


def tiny_demo_db(tmp):
    """Three frames (two pink, one blue) with distinct images, marked as a demo copy."""
    from PIL import Image
    db = str(Path(tmp) / "break.db")
    c = sqlite3.connect(db)
    c.executescript(catalog.SCHEMA)
    for n, (pid, colour) in enumerate([("F1", "pink"), ("F2", "pink"), ("F3", "blue")]):
        paths = []
        for v in ("front", "side"):
            p = Path(tmp) / ("%s_%s.png" % (pid, v))
            Image.new("RGB", (24, 16), (250, 250 - (v == "side") * 5, 250 - n)).save(p)
            paths.append(str(p))
        c.execute("INSERT INTO products (product_id,name,color,colors,shape,rim,front_path,side_path,size_group,size) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?)", (pid, "%s frame %s" % (colour.title(), pid), colour,
                                                   json.dumps([colour]), "round", "full rim", paths[0], paths[1],
                                                   "medium", "medium"))
    config.mark_demo(c)
    c.commit()
    c.close()
    return db


def break_case_demo(db=None, query="pastel pink frames", out=print):
    """Repair a dead end so it leaves an active case, then stage a correction that contradicts it and show
    staging refusing it. Works on a throwaway database; --db PATH uses a copy of that database instead."""
    tmp = tempfile.mkdtemp(prefix="lens-break-")
    if db:
        work = make_demo_copy(db, str(Path(tmp) / "copy.db"))
    else:
        work = tiny_demo_db(tmp)
    out("=== SIMULATED: scripted fake tagger and rule-based guard, no paid calls, throwaway demo database ===")
    Engine(work).search(query)
    con = sqlite3.connect(work)
    try:
        de = con.execute("SELECT id FROM dead_ends ORDER BY id LIMIT 1").fetchone()
        if de:
            res = deadends.repair(con, de[0], fakes.FakeGuard(), _Scripted() if not db else fakes.PixelVision(),
                                  run_id="break-demo")
            out("[1] dead end #%d repaired: %s; cases: %s" % (de[0], res["status"], res["cases"]))
        case = con.execute("SELECT id FROM search_cases WHERE status='active' ORDER BY id LIMIT 1").fetchone()
        if not case:
            out("no active case to break")
            return 1
        r = deadends.break_case(con, case[0])
        out("[2] staging a correction that contradicts case %d: set %s of %s to %r" % (
            r["case_id"], r["field"], r["frame_id"], r["new_value"]))
        out("[3] %s" % ("REJECTED by staging" if r["rejected"] else "NOT REJECTED"))
        out("    %s" % r["assertion"])
        out("    failing checks: %s" % r["failed_checks"])
        out("[4] live catalogue fingerprint before %s, after %s (%s)" % (
            r["before"], r["after"], "unchanged" if r["before"] == r["after"] else "CHANGED"))
        return 0 if r["rejected"] and r["before"] == r["after"] else 1
    finally:
        con.close()


REVIEW_FRAME = "SYN-Pe37b583c52df417c"


def review_close(db, approve=None):
    """Inspect q08 by default. Never substitute a different queued change."""
    path = Path(db).resolve()
    if path.name == "app_tagged.db" or not path.is_file():
        raise SystemExit("Supply an existing demo copy with --db")
    con = sqlite3.connect(path)
    try:
        rows = con.execute("SELECT f.id,f.payload_hash,f.new_value,d.id FROM fixes f "
                           "JOIN dead_ends d ON f.source='dead_end:' || d.id "
                           "WHERE f.status='queued' AND f.tier=2 AND f.field='pastel' AND f.product_id=? "
                           "AND lower(d.query) IN ('pastel pink glasses','pastel pink frames','pastel pink')",
                           (REVIEW_FRAME,)).fetchall()
        if not rows:
            print(f"[a] No queued tier-2 pastel fix for {REVIEW_FRAME}.")
            print("[b] Nothing approved.")
            for de_id, in con.execute("SELECT id FROM dead_ends WHERE lower(query) IN "
                                      "('pastel pink glasses','pastel pink frames','pastel pink')"):
                de = deadends._de(con, de_id)
                before = deadends.snapshot(con, de)["count"]
                after = deadends.snapshot(con, de)["count"]
                print(f"[c] Dead end #{de_id} exact {before} -> {after} (no change), stored status {de['status']}.")
                print("    No recovery under _recovered.")
            print("[d] No new regression case.")
            print("[e] Staging skipped because no fix was approved.")
            return 1
        for fid, _, value, de_id in rows:
            print(f"[a] Dead end #{de_id}, queued tier-2 fix #{fid}, {REVIEW_FRAME} pastel={value}")
        selected = next((row for row in rows if row[0] == approve), None)
        if not selected:
            print("[b] Nothing approved. Supply --approve with a listed fix id.")
            return 1
        fid, expected, _, _ = selected
        session = "cli-" + trace.new_run_id()
        result = actions.approve_fix(con, "catalogue", fid, expected, session, reviewer_session=session)
        print(f"[b] Reviewer {session}, fix #{fid} {result['outcome']}")
        if result["outcome"] != "published":
            print(result["reasons"])
            return 1
        review = result["review"]
        print(f"[c] Replay exact {review['before']['count']} -> {review['after']['count']}, status {review['status']}")
        case = next((c for c in review["cases"] if c["product_id"] == REVIEW_FRAME), None)
        if not case:
            print("[d] No new regression case for this frame.")
            print("[e] Staging skipped.")
            return 1
        key = "case:search:%d" % case["case_id"]
        print(f"[d] {key} passed={case['passed']}")
        before = deadends.fingerprint(con)
        ok, bad, _ = actions.stage_and_check(con, {"product_id": REVIEW_FRAME, "field": "pastel",
                                                   "new_value": "0.2"}, "staging")
        after = deadends.fingerprint(con)
        print(f"[e] {REVIEW_FRAME} pastel=0.2 staging {'PASS' if ok else 'REJECT'}, failing checks {bad}")
        print(f"    Catalogue fingerprint {before} -> {after} ({'unchanged' if before == after else 'CHANGED'})")
        return 0 if case["passed"] and not ok and key in bad and before == after else 1
    finally:
        con.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", nargs="?", const="data/demo_live.db", metavar="PATH",
                    help="fresh demo copy of data/app_tagged.db with one open dead end, then stop")
    ap.add_argument("--control", action="store_true",
                    help="with --reset: also serve the app and the /control screen on 0.0.0.0:8010 over the demo copy, "
                         "with the autopilot repairing new dead ends live")
    ap.add_argument("--break-case", action="store_true",
                    help="stage a correction that contradicts a just-activated case and show staging refuse it")
    ap.add_argument("--review-close", action="store_true", help="inspect or approve the q08 fix on a demo copy")
    ap.add_argument("--approve", type=int, metavar="FIX_ID")
    ap.add_argument("--db", default=None)
    ap.add_argument("--query", default="pastel pink frames")
    ap.add_argument("--make-demo-copy", metavar="PATH", help="write a marked demo copy of --db and stop")
    a = ap.parse_args(argv)
    if a.review_close:
        if not a.db:
            ap.error("--review-close requires --db pointing to a copy")
        return review_close(a.db, a.approve)
    if a.approve is not None:
        ap.error("--approve requires --review-close")
    if a.break_case:
        return break_case_demo(a.db, a.query)
    a.db = a.db or "data/app.db"
    if a.reset:
        dst, de = reset(dst=a.reset)
        if a.control and len(de) == 1:
            return serve_control(dst)
        return 0 if len(de) == 1 else 1
    if a.make_demo_copy:
        print(make_demo_copy(a.db, a.make_demo_copy))
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="lens-demo-"))
    db = str(tmp / "copy.db")
    make_demo_copy(a.db, db)
    print("=== %s ===" % fakes.FAKE_LABEL)
    print("database copy: %s (source untouched)" % db)
    eng = Engine(db)
    print("\n[1] SEARCH  %r" % a.query)
    show("    before:", eng.search(a.query))
    con = sqlite3.connect(db)
    rows = con.execute("SELECT id,reason,status,occurrences FROM dead_ends").fetchall()
    con.close()
    print("\n[2] DEAD END recorded: %s" % rows)
    print("\n[3] REPAIR")
    res = repair.run_dead_ends(db)
    print("\n[4] RERUN  %r" % a.query)
    show("    after: ", eng.search(a.query))
    con = sqlite3.connect(db)
    print("    dead end now:", con.execute("SELECT id,status,note FROM dead_ends").fetchall())
    con.close()
    print("    before/after frames meeting every condition: %s -> %s" % (
        res[0]["before"]["count"] if res else "-", res[0]["after"]["count"] if res else "-"))
    print("    cost $%s, %ss" % ((res[0]["report"]["cost_usd"], res[0]["report"]["seconds"]) if res else ("-", "-")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
