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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--query", default="pastel pink frames")
    ap.add_argument("--make-demo-copy", metavar="PATH", help="write a marked demo copy of --db and stop")
    a = ap.parse_args(argv)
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
