"""Scripted run of the whole loop on a COPY of the database, with fake model clients.

    uv run python -m app.demo_loop [--db data/app.db] [--query "pastel pink frames"]

search (dead end) -> dead end recorded -> repair (tag, propose, publish) -> same search again.
Nothing here calls a paid model, and the source database is never opened for writing.
"""
import argparse
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from app import config, fakes, repair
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", nargs="?", const="data/demo_live.db", metavar="PATH",
                    help="fresh demo copy of data/app_tagged.db with one open dead end, then stop")
    ap.add_argument("--control", action="store_true",
                    help="with --reset: also serve the app and the /control screen on 0.0.0.0:8010 over the demo copy, "
                         "with the autopilot repairing new dead ends live")
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--query", default="pastel pink frames")
    ap.add_argument("--make-demo-copy", metavar="PATH", help="write a marked demo copy of --db and stop")
    a = ap.parse_args(argv)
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
