"""Control room: a live screen of searches, dead ends and the repair agent, plus a QR code for phones.

GET /control          the page
GET /control/stream   Server-Sent Events
GET /control/metrics  counters for this session
GET /control/qr       QR code (SVG) for the shopper URL on the LAN
Nothing sent from here carries notes, prescriptions or evidence text: every payload is rebuilt from fixed keys.
"""
import io
import json
import os
import socket
import sqlite3
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from app import autopilot, config

def require_reviewer(request: Request):
    from app.ops import _role
    if _role(request) != "catalogue":
        raise HTTPException(403, "reviewer PIN session required")


router = APIRouter(dependencies=[Depends(require_reviewer)])
DB_PATH = None  # tests set it; otherwise APP_DB is read on every request
HTML = Path(__file__).parent / "static" / "control.html"
POLL = 0.4
_started = False


def _db():
    return DB_PATH or config.db_path()


def _con():
    return autopilot.connect(_db())


def _has(con, table):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone() is not None


def _j(s, default=None):
    try:
        return json.loads(s) if s else default
    except (TypeError, ValueError):
        return default


def layer_of(reasons):
    """Which layer stopped an action: the guard model, or the policy rules (evidence, role, field, injection)."""
    return "guard" if any(str(r).lower().startswith("guard") for r in reasons or []) else "policy"


def _clean_reasons(reasons):
    # a reason can quote the shopper's note ("note withheld from the guard: ..."), so those never go out
    return [str(r)[:200] for r in reasons or [] if "note" not in str(r).lower()][:6]


# ---------------------------------------------------------------- stream
def fix_event(row):
    """row: dict of a fixes row. Only fixed keys leave; no evidence, note or payload."""
    g = _j(row.get("guard"), {}) or {}
    reasons = _clean_reasons(_j(row.get("reasons"), []))
    verifier = next((r for r in reasons if "signal" in r or "evidence" in r or "confidence" in r), None)
    return {"id": row["id"], "product_id": row["product_id"], "field": row["field"], "old": row["old_value"],
            "new": row["new_value"], "status": row["status"], "tier": row["tier"], "run_id": row["run_id"],
            "simulated": bool(row.get("simulated")), "verifier": verifier, "reasons": reasons,
            "guard": {k: (str(g[k])[:200] if k == "reason" else g[k]) for k in ("ran", "allow", "risk", "reason", "available")
                      if k in g}}


def action_event(row):
    reasons = _clean_reasons(_j(row.get("reasons"), []))
    return {"id": row["id"], "action": row["action"], "role": row["role"], "decision": row["decision"],
            "tier": row["tier"], "outcome": row["outcome"], "reasons": reasons, "layer": layer_of(reasons)}


def _rows(con, sql, args=()):
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.row_factory = None


class Cursor:
    """What a stream connection has already sent."""

    def __init__(self, since):
        self.ev = self.edge = self.act = 0
        self.fix_sent = set()
        self.since = since


def poll(con, cur, db=None):
    """New events since the last poll as [(ts, {uid, type, ...})] sorted by time."""
    out = []
    for r in _rows(con, "SELECT id,ts,run_id,kind,payload FROM control_events WHERE id>? AND ts>=? ORDER BY id LIMIT 500",
                   (cur.ev, cur.since)):
        cur.ev = r["id"]
        out.append((r["ts"], {"uid": "e%d" % r["id"], "type": "event", "kind": r["kind"], "run_id": r["run_id"],
                              "ts": r["ts"], "data": _j(r["payload"], {})}))
    if _has(con, "edges"):
        for r in _rows(con, "SELECT id,src,rel,dst,source,ts FROM edges WHERE id>? AND ts>=? ORDER BY id LIMIT 200",
                       (cur.edge, cur.since)):
            cur.edge = r["id"]
            out.append((r["ts"], {"uid": "g%d" % r["id"], "type": "edge", "ts": r["ts"],
                                  "data": {"src": r["src"], "rel": r["rel"], "dst": r["dst"]}}))
    if _has(con, "actions"):
        for r in _rows(con, "SELECT id,ts,role,action,decision,tier,reasons,outcome FROM actions WHERE id>? AND ts>=? "
                            "AND role!='agent' ORDER BY id LIMIT 100", (cur.act, cur.since)):
            cur.act = r["id"]
            out.append((r["ts"], {"uid": "a%d" % r["id"], "type": "action", "ts": r["ts"], "data": action_event(r)}))
    if _has(con, "fixes"):
        for r in _rows(con, "SELECT * FROM fixes WHERE ts>=? AND status IN ('published','queued','blocked','rolled_back',"
                            "'rejected') ORDER BY id LIMIT 300", (cur.since,)):
            key = (r["id"], r["status"])
            if key in cur.fix_sent:
                continue
            cur.fix_sent.add(key)
            out.append((r["ts"], {"uid": "f%d-%s" % (r["id"], r["status"]), "type": "fix", "ts": r["ts"],
                                  "data": fix_event(r)}))
    out.sort(key=lambda t: t[0])
    return out


def sse(ev):
    return "id: %s\ndata: %s\n\n" % (ev["uid"], json.dumps(ev, default=str))


def stream_events(db, since=None, max_polls=None, sleep=time.sleep):
    """Generator of SSE text. max_polls is for tests; the endpoint runs until the client leaves."""
    since = autopilot.SESSION_START if since is None else since
    n = 0
    last_beat = time.time()
    cur = None
    while max_polls is None or n < max_polls:
        n += 1
        try:
            autopilot.mirror(db, since)
            con = autopilot.connect(db)
            try:
                cur = cur or Cursor(since)
                events = poll(con, cur)
            finally:
                con.close()
        except sqlite3.Error:
            events = []
        for _, ev in events:
            yield sse(ev)
            last_beat = time.time()
        if time.time() - last_beat > 10:
            yield ": keep-alive\n\n"
            last_beat = time.time()
        if max_polls is None or n < max_polls:
            sleep(POLL)


# ---------------------------------------------------------------- metrics
def _pct(vals, p):
    if not vals:
        return None
    v = sorted(vals)
    return round(v[min(len(v) - 1, int(round(p * (len(v) - 1))))], 1)


def metrics(con, db, since):
    q = lambda sql, a=(): con.execute(sql, a).fetchone()[0]  # noqa: E731
    out = {"since": since, "searches": 0, "dead_end_searches": 0, "dead_end_rate": 0.0, "p50_ms": None, "p95_ms": None}
    if _has(con, "trace_steps"):
        runs = {}
        for run_id, name, ms, verdict in con.execute("SELECT run_id,name,latency_ms,verdict FROM trace_steps WHERE ts>=?",
                                                     (since,)):
            r = runs.setdefault(run_id, {"ms": 0.0, "dead": False, "search": False})
            if name == "request_total":
                r["total"] = ms
            elif name != "verify_evidence":
                r["ms"] += ms or 0
            if name == "parse":
                r["search"] = True
            if name == "relax" or (name == "filter_rank" and verdict == "no_match"):
                r["dead"] = True
        de_runs = {r[0] for r in con.execute("SELECT run_id FROM dead_ends")} if _has(con, "dead_ends") else set()
        searches = {k: v for k, v in runs.items() if v["search"] and not str(k).startswith("dead-end-")}
        out["searches"] = len(searches)
        out["dead_end_searches"] = sum(1 for k, v in searches.items() if v["dead"] or k in de_runs)
        out["dead_end_rate"] = round(out["dead_end_searches"] / len(searches), 3) if searches else 0.0
        times = [v.get("total") or v["ms"] for v in searches.values()]
        out["p50_ms"], out["p95_ms"] = _pct(times, 0.5), _pct(times, 0.95)
    de = {"fixed": 0, "still_open": 0, "unmet_demand": 0, "open": 0}
    if _has(con, "dead_ends"):
        for st, n in con.execute("SELECT status,COUNT(*) FROM dead_ends WHERE updated>=? GROUP BY status", (since,)):
            de[st] = de.get(st, 0) + n
        out["open_now"] = q("SELECT COUNT(*) FROM dead_ends WHERE status='open'")
    out["repairs"] = de
    tiers = {"published": 0, "queued": 0, "blocked": 0}
    if _has(con, "fixes"):
        for st, n in con.execute("SELECT status,COUNT(*) FROM fixes WHERE ts>=? GROUP BY status", (since,)):
            if st in tiers:
                tiers[st] += n
    out["fixes"] = tiers
    out["edges_added"] = q("SELECT COUNT(*) FROM edges WHERE ts>=?", (since,)) if _has(con, "edges") else 0
    spent = 0.0
    if _has(con, "traces"):
        spent = q("SELECT COALESCE(SUM(cost_usd),0) FROM traces WHERE ts>=?", (since,))
    try:
        from app import llm
        b = llm.budget(db, llm.BEDROCK_CAP_USD if llm.provider() == "bedrock" else None)
    except Exception:  # noqa: BLE001
        b = {}
    out["spend"] = {"session_usd": round(spent, 4), "runtime_spent": b.get("runtime_spent"),
                    "runtime_cap": b.get("runtime_cap"), "runtime_left": b.get("runtime_left")}
    out["demo_copy"] = config.is_demo(con)
    out["autopilot"] = dict(autopilot.STATE)
    return out


@router.get("/control")
def page():
    return FileResponse(HTML)


@router.get("/control/metrics")
def get_metrics():
    con = _con()
    try:
        return metrics(con, _db(), autopilot.SESSION_START)
    finally:
        con.close()


@router.get("/control/stream")
def stream():
    return StreamingResponse(stream_events(_db()), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/control/graph")
def graph_seed():
    """A few busy trait nodes and frames, so the graph is not empty before the first fix."""
    con = _con()
    try:
        if not _has(con, "edges"):
            return {"edges": []}
        top = [r[0] for r in con.execute("SELECT dst FROM edges WHERE rel='has_trait' AND active=1 AND ts<? "
                                         "GROUP BY dst ORDER BY COUNT(*) DESC LIMIT 7", (autopilot.SESSION_START,))]
        edges = []
        for t in top:
            for s in con.execute("SELECT src FROM edges WHERE rel='has_trait' AND dst=? AND active=1 LIMIT 3", (t,)):
                edges.append({"src": s[0], "rel": "has_trait", "dst": t})
        return {"edges": edges}
    finally:
        con.close()


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; this picks the interface that has a route
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def shopper_url(request):
    env = os.environ.get("CONTROL_PUBLIC_URL")
    if env:
        return env
    port = request.url.port or 80
    return "http://%s:%s/" % (lan_ip(), port)


def qr_svg(url):
    try:
        import segno
    except ImportError:
        return None
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=10, border=3, dark="#000", light="#fff",
                                    xmldecl=False, nl=False)
    return buf.getvalue().decode()


@router.get("/control/qr")
def qr(request: Request):
    url = shopper_url(request)
    svg = qr_svg(url)
    if svg is None:
        return JSONResponse({"url": url, "svg": None})
    return Response(svg, media_type="image/svg+xml", headers={"X-Shopper-Url": url, "Cache-Control": "no-store"})


@router.get("/control/url")
def url_only(request: Request):
    return {"url": shopper_url(request)}


def _start_autopilot():
    global _started
    if not _started:
        _started = True
        autopilot.start_if_enabled(_db())


@router.on_event("startup")
def _startup():
    _start_autopilot()


from app.control_views import api as _api  # noqa: E402
router.include_router(_api)
