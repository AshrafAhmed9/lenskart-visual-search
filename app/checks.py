"""Behaviour checks used by staging: real searches over an index built from a given connection.

search_checks(con) builds rank.Index(con) from the live database or the in-memory staging copy,
runs a fixed set of generic queries and every active search case through the deterministic parser,
rank and verify, and returns {check_name: bool}. Checks are about behaviour (every result meets its
conditions, an expected frame is present or absent), never about exact ordering.

Search cases come from shopper "wrong result" reports. A shopper's claim is not proof, so a case
starts as `open` and never blocks anything. It becomes `active` when a published fix makes it pass,
or when the catalogue role confirms it.
"""
import json
import time


DDL = """
CREATE TABLE IF NOT EXISTS search_cases (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, query TEXT, conditions TEXT, product_id TEXT,
  expect TEXT DEFAULT 'absent', status TEXT DEFAULT 'open', feedback_id INTEGER UNIQUE, run_id TEXT,
  note TEXT, fix_id INTEGER
);
CREATE TABLE IF NOT EXISTS dead_ends (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, updated REAL, run_id TEXT, query TEXT, conditions TEXT,
  key TEXT UNIQUE, reason TEXT, status TEXT DEFAULT 'open', occurrences INTEGER DEFAULT 1,
  before TEXT, after TEXT, report TEXT, note TEXT
);
"""
GENERIC_QUERIES = [
    "black frames", "not black thin metal small face", "transparent frames", "pastel pink frames",
    "full rim blue", "rimless frames", "round tortoise acetate", "cat eye red", "gold aviator",
    "square frames under 3000", "not round",
]


def init(con):
    con.executescript(DDL)
    if "simulated" not in {r[1] for r in con.execute("PRAGMA table_info(dead_ends)")}:
        con.execute("ALTER TABLE dead_ends ADD COLUMN simulated INTEGER DEFAULT 0")


def _split(conds):
    c = conds or {}
    return list(c.get("must") or []), list(c.get("prefer") or []), list(c.get("avoid") or [])


def _engine(con):
    from app.search import Engine  # late: search imports deadends, which imports this module
    return Engine(con=con)


def evaluate_case(eng, case):
    """True when the case's expectation holds through the shopper entry point (Engine.search).
    present: the frame is in the top 10 of a real match. absent: it is not in the top 10, or the search
    says plainly that nothing matches."""
    r = eng.search(case["query"], trace_on=False, k=10)
    top = [c["product_id"] for c in r["results"][:10]]
    if case["expect"] == "present":
        return case["product_id"] in top and not r["no_match"]
    return case["product_id"] not in top or bool(r["no_match"])


def _cases(con, status):
    cols = ["id", "query", "conditions", "product_id", "expect", "status"]
    return [dict(zip(cols, r)) for r in con.execute(
        "SELECT id,query,conditions,product_id,expect,status FROM search_cases WHERE status=? ORDER BY id", (status,))]


def search_checks(con):
    """{check: bool} from real searches on this connection (live, or the staging copy)."""
    init(con)
    eng = _engine(con)
    res = {}
    for q in GENERIC_QUERIES:
        r = eng.search(q, trace_on=False)
        res["search:" + q] = bool(r["results"]) and not r["no_match"] and not r["unavailable"]  # real, fully checked matches must not turn into none
        res["search:%s:verified" % q] = not r["verify_dropped"]  # and every result meets its conditions
    for c in _cases(con, "active"):
        res["case:search:%d" % c["id"]] = evaluate_case(eng, c)
    return res


def record_open_case(con, query, conditions, product_id, feedback_id, run_id, note=""):
    """Idempotent per feedback row. Returns the case id."""
    init(con)
    r = con.execute("SELECT id FROM search_cases WHERE feedback_id=?", (feedback_id,)).fetchone()
    if r:
        return r[0]
    cur = con.execute("INSERT INTO search_cases (ts,query,conditions,product_id,expect,status,feedback_id,run_id,note) "
                      "VALUES (?,?,?,?,?,?,?,?,?)",
                      (time.time(), query, json.dumps(conditions), product_id, "absent", "open", feedback_id,
                       run_id, (note or "")[:300]))
    con.commit()
    return cur.lastrowid


def activate_passing(con, product_id, fix_id):
    """After a publish: open cases for this frame that now pass become active. -> ids activated."""
    init(con)
    rows = [dict(zip(["id", "query", "conditions", "product_id", "expect"], r)) for r in con.execute(
        "SELECT id,query,conditions,product_id,expect FROM search_cases WHERE status='open' AND product_id=?",
        (product_id,))]
    if not rows:
        return []
    eng = _engine(con)
    done = []
    for c in rows:
        if evaluate_case(eng, c):
            con.execute("UPDATE search_cases SET status='active', fix_id=? WHERE id=?", (fix_id, c["id"]))
            done.append(c["id"])
    con.commit()
    return done


def set_status(con, case_id, status):
    init(con)
    cur = con.execute("UPDATE search_cases SET status=? WHERE id=? AND status IN ('open','active')", (status, case_id))
    con.commit()
    return cur.rowcount == 1
