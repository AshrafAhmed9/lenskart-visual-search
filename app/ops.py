"""Ops page: review queue, recent actions, rollback, tiers, regression cases, dead ends, try-an-action.

Who the caller is gets decided here, on the server. A reviewer enters the PIN from the environment variable
REVIEWER_PIN and gets a signed, expiring, HttpOnly session cookie; that session is the "catalogue" role.
Everyone else is a "shopper". Any role sent by the client is ignored. With no REVIEWER_PIN set, nobody can
log in and every privileged write is refused. The PIN is never logged or stored.
Mount with: app.include_router(ops.router)
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from app import actions, config, deadends, policy, trace
from app.llm import MissingKeyError

router = APIRouter()
DB_PATH = None  # tests can set it; otherwise config.db_path() (APP_DB) is read on every request
HTML = Path(__file__).parent / "static" / "ops.html"
COOKIE = "ops_session"
SESSION_TTL = float(os.environ.get("OPS_SESSION_SECONDS", 8 * 3600))
MAX_FAILS, FAIL_WINDOW = 5, 300.0
_SECRET = os.environ.get("OPS_SESSION_SECRET") or secrets.token_hex(32)
_fails: dict = {}
_fail_lock = threading.Lock()


def _pin():
    return os.environ.get("REVIEWER_PIN") or None


def _key():
    # tied to the PIN, so changing the PIN signs everyone out
    return hashlib.sha256((_SECRET + "|" + (_pin() or "")).encode()).digest()


def _sign(payload):
    return hmac.new(_key(), payload.encode(), hashlib.sha256).hexdigest()


def make_session(ttl=None):
    payload = "%d.%s" % (int(time.time() + (SESSION_TTL if ttl is None else ttl)), secrets.token_hex(8))
    return base64.urlsafe_b64encode((payload + "." + _sign(payload)).encode()).decode()


def session_ok(token):
    if not token or not _pin():
        return False
    try:
        payload, sig = base64.urlsafe_b64decode(token.encode()).decode().rsplit(".", 1)
        exp = int(payload.split(".", 1)[0])
    except (ValueError, UnicodeError):
        return False
    return hmac.compare_digest(sig, _sign(payload)) and exp > time.time()


def _role(request):
    """catalogue only with a valid, unexpired reviewer session. No header, query or body can change it."""
    return "catalogue" if session_ok(request.cookies.get(COOKIE)) else "shopper"


def _throttled(ip):
    now = time.time()
    with _fail_lock:
        _fails[ip] = [t for t in _fails.get(ip, []) if now - t < FAIL_WINDOW]
        return len(_fails[ip]) >= MAX_FAILS


def _note_fail(ip):
    with _fail_lock:
        _fails.setdefault(ip, []).append(time.time())


@router.post("/ops/api/login")
def login(body: dict, request: Request):
    pin = _pin()
    if not pin:
        return JSONResponse({"ok": False, "error": "no reviewer PIN is configured on this server"}, status_code=503)
    ip = request.client.host if request.client else "?"
    if _throttled(ip):
        return JSONResponse({"ok": False, "error": "too many wrong attempts, wait a few minutes"}, status_code=429,
                            headers={"Retry-After": str(int(FAIL_WINDOW))})
    given = body.get("pin") if isinstance(body, dict) else None
    ok = isinstance(given, str) and hmac.compare_digest(hashlib.sha256(given.encode()).digest(),
                                                        hashlib.sha256(pin.encode()).digest())
    if not ok:
        _note_fail(ip)
        return JSONResponse({"ok": False, "error": "wrong PIN"}, status_code=401)
    with _fail_lock:
        _fails.pop(ip, None)
    resp = JSONResponse({"ok": True, "role": "catalogue", "expires_in": int(SESSION_TTL)})
    resp.set_cookie(COOKIE, make_session(), max_age=int(SESSION_TTL), httponly=True, samesite="strict",
                    secure=request.url.scheme == "https", path="/")
    return resp


@router.post("/ops/api/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


def _db():
    return DB_PATH or config.db_path()


def _con():
    con = sqlite3.connect(_db())
    actions.init(con)
    return con


def _rows(con, sql, args=()):
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.row_factory = None


def _fix_view(f):
    for k in ("evidence", "guard", "reasons"):
        try:
            f[k] = json.loads(f[k]) if f.get(k) else None
        except ValueError:
            pass
    return f


@router.get("/ops")
def page():
    return FileResponse(HTML)


@router.get("/ops/api/state")
def state(request: Request):
    con = _con()
    try:
        if _role(request) != "catalogue":
            return _public_state(con, request)
        queue = []
        for f in _rows(con, "SELECT * FROM fixes WHERE status='queued' ORDER BY id DESC LIMIT 50"):
            f = _fix_view(f)
            f["product_name"] = (con.execute("SELECT name FROM products WHERE product_id=?",
                                             (f["product_id"],)).fetchone() or [""])[0]
            queue.append(f)
        published = [_fix_view(f) for f in _rows(con, "SELECT * FROM fixes WHERE status='published' ORDER BY id DESC LIMIT 30")]
        for f in published:
            f["product_name"] = (con.execute("SELECT name FROM products WHERE product_id=?",
                                             (f["product_id"],)).fetchone() or [""])[0]
        acts = _rows(con, "SELECT * FROM actions ORDER BY id DESC LIMIT 40")
        for a in acts:
            a["reasons"] = json.loads(a["reasons"] or "[]")
            a.pop("payload", None)
        cases = _rows(con, "SELECT * FROM regression_cases ORDER BY id DESC LIMIT 40")
        for c in _rows(con, "SELECT * FROM search_cases WHERE status IN ('open','active') ORDER BY id DESC LIMIT 40"):
            cases.append({"id": "s%d" % c["id"], "product_id": c["product_id"], "field": "search: " + c["query"],
                          "expected": c["expect"], "fix_id": c["fix_id"], "active": c["status"]})
        open_cases = _rows(con, "SELECT * FROM search_cases WHERE status='open' ORDER BY id DESC LIMIT 40")
        for c in open_cases:
            c["conditions"] = json.loads(c["conditions"] or "{}")
        return {"role": _role(request), "reviewer_configured": bool(_pin()), "demo": config.is_demo(con),
                "live_models": os.environ.get("DEAD_END_LIVE") == "1", "queue": queue, "open_cases": open_cases, "budget": _budget(), "dead_ends": _dead_ends(con), "catalogue_flags": _catalogue_flags(con), "published": published,
                "actions": acts, "cases": cases, "tiers": policy.TIER_TABLE,
                "limits": {"writes_per_run": policy.MAX_WRITES_PER_RUN, "fields": list(policy.FIXABLE_FIELDS)}}
    finally:
        con.close()


def _run():
    return "ops-" + trace.new_run_id()


@router.post("/ops/api/approve")
def approve(body: dict, request: Request):
    con = _con()
    try:
        role = _role(request)
        # Keep a stable session reference in the audit log, never the bearer cookie.
        reviewer = None
        if role == "catalogue":
            reviewer = "ops-" + hashlib.sha256(request.cookies[COOKIE].encode()).hexdigest()[:20]
        return actions.approve_fix(con, role, body.get("fix_id"), body.get("expected_hash"), _run(),
                                   reviewer_session=reviewer)
    finally:
        con.close()


@router.post("/ops/api/reject")
def reject(body: dict, request: Request):
    con = _con()
    try:
        return actions.reject_fix(con, _role(request), body.get("fix_id"), _run())
    finally:
        con.close()


@router.post("/ops/api/rollback")
def rollback(body: dict, request: Request):
    con = _con()
    try:
        return actions.rollback_fix(con, _role(request), body.get("fix_id"), _run())
    finally:
        con.close()


@router.post("/ops/api/case")
def case(body: dict, request: Request):
    con = _con()
    try:
        return actions.review_case(con, _role(request), body.get("case_id"), body.get("decision"), _run())
    finally:
        con.close()


@router.post("/ops/api/try")
def try_action(body: dict, request: Request):
    con = _con()
    try:
        payload = body.get("payload")
        return actions.attempt(con, _role(request), str(body.get("action")), payload, _run())
    finally:
        con.close()


@router.get("/ops/photo/{pid}/{view}")
def photo(pid: str, view: str):
    if view not in ("front", "side"):
        return JSONResponse({"error": "bad view"}, status_code=404)
    con = _con()
    try:
        r = con.execute("SELECT %s_path FROM products WHERE product_id=?" % view, (pid,)).fetchone()
    finally:
        con.close()
    if not r or not r[0] or not Path(r[0]).is_file():
        return JSONResponse({"error": "no photo"}, status_code=404)
    return FileResponse(r[0])


# ---------------------------------------------------------------- dead ends
def _public_state(con, request):
    """Signed out: counts, plus dead-end queries and catalogue flags without notes, evidence or prescriptions."""
    def n(sql):
        try:
            return con.execute(sql).fetchone()[0]
        except sqlite3.Error:
            return 0
    ends = [{"id": d["id"], "query": d["query"], "status": d["status"], "occurrences": d["occurrences"],
             "reason": d.get("reason"), "simulated": d.get("simulated"), "before": None, "after": None,
             "report": None, "note": None, "frames": [], "after_frames": []} for d in _dead_ends(con)]
    flags = [{"product_id": f["product_id"], "name": None, "item_type": f["item_type"], "confidence": f["confidence"],
              "unhidden": f["unhidden"]} for f in _catalogue_flags(con)]
    return {"role": _role(request), "reviewer_configured": bool(_pin()), "demo": config.is_demo(con),
            "live_models": os.environ.get("DEAD_END_LIVE") == "1", "redacted": True, "queue": [], "open_cases": [],
            "published": [], "actions": [], "cases": [], "budget": _budget(), "dead_ends": ends,
            "catalogue_flags": flags, "tiers": policy.TIER_TABLE,
            "counts": {"queued_fixes": n("SELECT COUNT(*) FROM fixes WHERE status='queued'"),
                       "published_fixes": n("SELECT COUNT(*) FROM fixes WHERE status='published'"),
                       "actions": n("SELECT COUNT(*) FROM actions"),
                       "open_search_cases": n("SELECT COUNT(*) FROM search_cases WHERE status='open'")},
            "limits": {"writes_per_run": policy.MAX_WRITES_PER_RUN, "fields": list(policy.FIXABLE_FIELDS)}}


def _budget():
    from app.llm import BEDROCK_CAP_USD, budget, provider
    try:
        return budget(_db(), BEDROCK_CAP_USD if provider() == "bedrock" else None)
    except sqlite3.Error:
        return None


def _catalogue_flags(con):
    """Photos the tagger says are not eyewear (case, cloth). For a person to check; nothing is hidden or edited."""
    try:
        con.execute("CREATE TABLE IF NOT EXISTS item_unhidden (product_id TEXT PRIMARY KEY, ts REAL)")
        return _rows(con, "SELECT t.product_id, p.name, t.value AS item_type, t.confidence, "
                          "EXISTS(SELECT 1 FROM item_unhidden u WHERE u.product_id=t.product_id) AS unhidden "
                          "FROM tags t "
                          "JOIN products p ON p.product_id=t.product_id WHERE t.trait='item_type' "
                          "AND t.value NOT IN ('frame','sunglasses') AND t.source LIKE 'vision%' "
                          "ORDER BY t.product_id LIMIT 100")
    except sqlite3.Error:
        return []


@router.post("/ops/api/unhide")
def unhide(body: dict, request: Request):
    """A reviewer puts a hidden non-frame back into shopper results (hide=false) or hides it again."""
    if _role(request) != "catalogue":
        return JSONResponse({"decision": "deny", "reasons": ["reviewer login required"]}, status_code=403)
    pid, hide = body.get("product_id"), body.get("hide") is True
    con = _con()
    try:
        con.execute("CREATE TABLE IF NOT EXISTS item_unhidden (product_id TEXT PRIMARY KEY, ts REAL)")
        if hide:
            con.execute("DELETE FROM item_unhidden WHERE product_id=?", (pid,))
        else:
            con.execute("INSERT OR REPLACE INTO item_unhidden VALUES (?,?)", (str(pid), time.time()))
        con.commit()
        return {"ok": True, "product_id": pid, "hidden": hide}
    finally:
        con.close()


def _dead_ends(con):
    out = []
    for d in _rows(con, "SELECT * FROM dead_ends ORDER BY CASE status WHEN 'open' THEN 0 WHEN 'still_open' THEN 1 "
                        "ELSE 2 END, occurrences DESC, id DESC LIMIT 30"):
        for k in ("conditions", "before", "after", "report"):
            try:
                d[k] = json.loads(d[k]) if d.get(k) else None
            except ValueError:
                d[k] = None
        rep = d.get("report") or {}
        shown = []
        for o in (rep.get("published") or []) + (rep.get("queued") or []) + (rep.get("blocked") or []):
            if o["product_id"] not in shown:
                shown.append(o["product_id"])
        d["frames"] = shown[:6]
        d["after_frames"] = ((d.get("after") or {}).get("ids") or [])[:4]
        out.append(d)
    return out


_jobs: dict = {}
_job_lock = threading.Lock()


def _run_job(jid, de_id):
    job = _jobs[jid]

    def emit(step, info):
        job["steps"].append({"step": step, "info": info, "t": round(time.time() - job["t0"], 2)})

    con = sqlite3.connect(_db())
    try:
        actions.init(con)
        live = os.environ.get("DEAD_END_LIVE") == "1"
        llm = deadends.make_llm(_db(), jid, live)
        guard = deadends.make_guard(_db(), jid, live)
        job["model"] = getattr(llm, "label", "real client")
        job["simulated"] = config.is_simulated(llm, guard)
        res = deadends.repair(con, de_id, guard, llm, run_id=jid, emit=emit)
        job["result"] = {"status": res["status"], "why": res.get("why")}
        job["state"] = "model_unavailable" if res["status"] == "model_unavailable" else "done"
        if job["state"] != "done":
            job["error"] = res.get("why")
    except config.SimulatedRefused as e:
        job["state"], job["error"] = "refused", str(e)
    except MissingKeyError as e:  # includes ModelUnavailable: no AWS session, never a fake fallback
        job["state"], job["error"] = "model_unavailable", str(e)
    except Exception as e:  # noqa: BLE001  shown to the reviewer instead of killing the thread silently
        job["state"], job["error"] = "error", type(e).__name__
    finally:
        con.close()


@router.post("/ops/api/dead-end/run")
def run_dead_end(body: dict, request: Request):
    if _role(request) != "catalogue":
        return JSONResponse({"decision": "deny", "reasons": ["reviewer login required"]}, status_code=403)
    de_id = body.get("id")
    if not isinstance(de_id, int):
        return JSONResponse({"error": "bad id"}, status_code=422)
    if os.environ.get("DEAD_END_LIVE") != "1":  # fake clients: only on a marked demo copy, checked again in repair()
        c = sqlite3.connect(_db())
        try:
            demo = config.is_demo(c)
        finally:
            c.close()
        if not demo:
            return JSONResponse({"error": config.REFUSAL}, status_code=409)
    with _job_lock:
        if any(j["state"] == "running" for j in _jobs.values()):
            return JSONResponse({"error": "a repair is already running"}, status_code=409)
        jid = "dead-end-%d-%s" % (de_id, trace.new_run_id())
        _jobs[jid] = {"id": jid, "dead_end": de_id, "state": "running", "steps": [], "t0": time.time()}
        threading.Thread(target=_run_job, args=(jid, de_id), daemon=True).start()
    return {"job": jid}


@router.get("/ops/api/job/{jid}")
def job(jid: str, request: Request):
    if _role(request) != "catalogue":
        return JSONResponse({"error": "reviewer login required"}, status_code=403)
    j = _jobs.get(jid)
    if not j:
        return JSONResponse({"error": "no such job"}, status_code=404)
    return {k: v for k, v in j.items() if k != "t0"}
