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

from app import parse as parser, rank, verify

DDL = """
CREATE TABLE IF NOT EXISTS search_cases (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, query TEXT, conditions TEXT, product_id TEXT,
  expect TEXT DEFAULT 'absent', status TEXT DEFAULT 'open', feedback_id INTEGER UNIQUE, run_id TEXT,
  note TEXT, fix_id INTEGER
);
"""
GENERIC_QUERIES = [
    "black frames", "not black thin metal small face", "transparent frames", "pastel pink frames",
    "full rim blue", "rimless frames", "round tortoise acetate", "cat eye red", "gold aviator",
    "square frames under 3000", "not round",
]


def init(con):
    con.executescript(DDL)


def _split(conds):
    c = conds or {}
    return list(c.get("must") or []), list(c.get("prefer") or []), list(c.get("avoid") or [])


def run_query(ix, must, prefer, avoid, text=""):
    """-> (kept product ids, dropped [(pid, reason)]) after rank and the independent verify pass."""
    unavailable = {c["field"] for c in must if not ix.has_values(c["field"])}
    prefer = prefer + [c for c in must if c["field"] in unavailable]
    must = [c for c in must if c["field"] not in unavailable]
    qtok = [w for w in parser.tokens(text) if len(w) > 2 and w not in parser._FILLER]
    ranked = ix.rank(must, prefer, avoid, qtok, k=len(ix))
    frames = [ix.frame(i) for i, _ in ranked]
    kept, dropped = verify.verify(frames, must, avoid, known_ids=set(ix.ids))
    return [f["product_id"] for f in kept], dropped


def evaluate_case(ix, case):
    """True when the case's expectation holds on this index."""
    if case["conditions"]:
        must, prefer, avoid = _split(json.loads(case["conditions"]))
    else:
        must, prefer, avoid = _split(parser.parse(case["query"], None, use_cache=False))
    kept, _ = run_query(ix, must, prefer, avoid, case["query"])
    present = case["product_id"] in set(kept)
    return present if case["expect"] == "present" else not present


def _cases(con, status):
    cols = ["id", "query", "conditions", "product_id", "expect", "status"]
    return [dict(zip(cols, r)) for r in con.execute(
        "SELECT id,query,conditions,product_id,expect,status FROM search_cases WHERE status=? ORDER BY id", (status,))]


def search_checks(con):
    init(con)
    ix = rank.Index(con)
    res = {}
    for q in GENERIC_QUERIES:
        p = parser.parse(q, None, use_cache=False)
        must, prefer, avoid = _split(p)
        _, dropped = run_query(ix, must, prefer, avoid, q)
        res["search:" + q] = not dropped
    for c in _cases(con, "active"):
        res["case:search:%d" % c["id"]] = evaluate_case(ix, c)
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
    ix = rank.Index(con)
    done = []
    for c in rows:
        if evaluate_case(ix, c):
            con.execute("UPDATE search_cases SET status='active', fix_id=? WHERE id=?", (fix_id, c["id"]))
            done.append(c["id"])
    con.commit()
    return done


def set_status(con, case_id, status):
    init(con)
    cur = con.execute("UPDATE search_cases SET status=? WHERE id=? AND status IN ('open','active')", (status, case_id))
    con.commit()
    return cur.rowcount == 1
