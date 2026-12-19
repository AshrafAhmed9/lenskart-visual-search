"""One place for the database setting, and the rule that fake models only touch demo copies.

The database is APP_DB (LENSKART_DB still works as a fallback). A "demo copy" is a database that holds a
row in `demo_marker`, which only the demo command writes. Code that uses a simulated (fake) model client
must call require_real_or_demo() before it writes anything: on any other database it refuses.
"""
import os
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REFUSAL = ("A model key is needed to repair the real catalogue. This database is not a demo copy, so simulated "
           "results are refused. Make a demo copy with: python -m app.demo_loop --make-demo-copy data/demo.db")


class SimulatedRefused(RuntimeError):
    """A fake model client was about to write to a database that is not a demo copy."""


def db_path():
    return os.environ.get("APP_DB") or os.environ.get("LENSKART_DB") or str(ROOT / "data/app.db")


def is_demo(con):
    try:
        return con.execute("SELECT 1 FROM demo_marker LIMIT 1").fetchone() is not None
    except sqlite3.Error:
        return False


def mark_demo(con, note="demo copy"):
    con.execute("CREATE TABLE IF NOT EXISTS demo_marker (id INTEGER PRIMARY KEY, ts REAL, note TEXT)")
    if not is_demo(con):
        con.execute("INSERT INTO demo_marker (ts,note) VALUES (?,?)", (time.time(), note))
    con.commit()


def is_simulated(*clients):
    return any(getattr(c, "simulated", False) for c in clients if c is not None)


def require_real_or_demo(con, *clients):
    """Raise SimulatedRefused if any client is simulated and this is not a demo copy. -> True if simulated."""
    sim = is_simulated(*clients)
    if sim and not is_demo(con):
        raise SimulatedRefused(REFUSAL)
    return sim
