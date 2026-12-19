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
  note TEXT, fix_id INTEGER, last_result INTEGER, last_run REAL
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
    have = {r[1] for r in con.execute("PRAGMA table_info(dead_ends)")}
    for col, ddl in (("simulated", "INTEGER DEFAULT 0"), ("attempts", "INTEGER DEFAULT 0")):
        if col not in have:
            con.execute("ALTER TABLE dead_ends ADD COLUMN %s %s" % (col, ddl))
    have = {r[1] for r in con.execute("PRAGMA table_info(search_cases)")}
    for col in ("last_result INTEGER", "last_run REAL"):  # databases made before these columns existed
        if col.split()[0] not in have:
            con.execute("ALTER TABLE search_cases ADD COLUMN " + col)


def _split(conds):
    c = conds or {}
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except ValueError:
            c = {}
    return list(c.get("must") or []), list(c.get("prefer") or []), list(c.get("avoid") or [])


def _engine(con):
    from app.search import Engine  # late: search imports deadends, which imports this module
    return Engine(con=con)


def case_request(case):
    """The full request a case replays: text plus size, face shape, rx, shopper id (and a photo reference id when
    one was kept). Old cases that only have a query replay as text alone."""
    c = case.get("conditions")
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except ValueError:
            c = None
    req = c.get("request") if isinstance(c, dict) else None
    if not isinstance(req, dict) or not (req.get("text") or case.get("query")):
        return {"text": case.get("query")}
    return {**req, "text": req.get("text") or case.get("query")}


def explain_case(eng, case):
    """-> (ok, detail). detail says what was expected and what the search returned, for a failed assertion."""
    req = case_request(case)
    r = eng.search(req["text"], req.get("shopper_id"), req.get("face_shape"), req.get("size"), req.get("rx"),
                   trace_on=False, k=10)
    top = [c["product_id"] for c in r["results"][:10]]
    if case["expect"] == "present":
        ok = case["product_id"] in top and not r["no_match"]
    else:
        ok = case["product_id"] not in top or bool(r["no_match"])
    want = "%s in the top 10 of a real match (no_match false)" % case["product_id"] if case["expect"] == "present" else \
        "%s not in the top 10" % case["product_id"]
    got = "top 10 %s%s" % (top, ", no_match" if r["no_match"] else "")
    if case["product_id"] in top and (case["expect"] == "absent" or r["no_match"]):
        must, _, _ = _split(case.get("conditions"))
        failures = []
        for cond in must:
            field = cond.get("field")
            if field:
                pos = eng.index.pos.get(case["product_id"])
                traits = eng.index.traits[pos] if pos is not None else {}
                current = (traits.get(field) or {}).get("value", "unknown")
                expected_value = cond.get("values", cond.get("value"))
                failures.append("%s=%s (now %s)" % (field, expected_value, current))
        got = "top 10 %s; %s still appears, but no longer matches %s" % (
            top, case["product_id"], ", ".join(failures) or "the stored condition")
    return ok, {"case_id": case.get("id"), "frame_id": case["product_id"], "expected": want, "got": got,
                "request": req}


def evaluate_case(eng, case):
    """True when the case's expectation holds through the shopper entry point (Engine.search), replaying the
    whole stored request. present: the frame is in the top 10 of a real match. absent: it is not in the top 10,
    or the search says plainly that nothing matches."""
    return explain_case(eng, case)[0]


def _cases(con, status):
    cols = ["id", "query", "conditions", "product_id", "expect", "status"]  # conditions carries the stored request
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


def record_open_case(con, query, conditions, product_id, feedback_id, run_id, note="", request=None):
    """Idempotent per feedback row. Returns the case id. `request` is the shopper's whole request, kept so the
    case replays it."""
    init(con)
    if request:
        conditions = {**(conditions or {}), "request": request}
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
