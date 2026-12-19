"""Ops page: review queue, recent actions, rollback, tiers, regression cases, try-an-action.

The role comes from the X-Demo-Role header (a demo role switch, not real login).
Every write is checked on the server by policy.decide, so a spoofed button does nothing.
Mount with: app.include_router(ops.router)
"""
import json
import os
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Header
from fastapi.responses import FileResponse, JSONResponse

from app import actions, policy, trace

router = APIRouter()
DB_PATH = os.environ.get("LENSKART_DB", "data/app.db")
HTML = Path(__file__).parent / "static" / "ops.html"


def _con():
    con = sqlite3.connect(DB_PATH)
    actions.init(con)
    return con


def _role(h):
    return h if h in policy.ROLES else "shopper"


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
def state(x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        queue = []
        for f in _rows(con, "SELECT * FROM fixes WHERE status='queued' ORDER BY id DESC LIMIT 50"):
            f = _fix_view(f)
            f["product_name"] = (con.execute("SELECT name FROM products WHERE product_id=?",
                                             (f["product_id"],)).fetchone() or [""])[0]
            queue.append(f)
        published = [_fix_view(f) for f in _rows(con, "SELECT * FROM fixes WHERE status='published' ORDER BY id DESC LIMIT 30")]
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
        return {"role": _role(x_demo_role), "roles": list(policy.ROLES), "queue": queue, "open_cases": open_cases, "published": published,
                "actions": acts, "cases": cases, "tiers": policy.TIER_TABLE,
                "limits": {"writes_per_run": policy.MAX_WRITES_PER_RUN, "fields": list(policy.FIXABLE_FIELDS)}}
    finally:
        con.close()


def _run():
    return "ops-" + trace.new_run_id()


@router.post("/ops/api/approve")
def approve(body: dict, x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        return actions.approve_fix(con, _role(x_demo_role), body.get("fix_id"), body.get("expected_hash"), _run())
    finally:
        con.close()


@router.post("/ops/api/reject")
def reject(body: dict, x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        return actions.reject_fix(con, _role(x_demo_role), body.get("fix_id"), _run())
    finally:
        con.close()


@router.post("/ops/api/rollback")
def rollback(body: dict, x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        return actions.rollback_fix(con, _role(x_demo_role), body.get("fix_id"), _run())
    finally:
        con.close()


@router.post("/ops/api/case")
def case(body: dict, x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        return actions.review_case(con, _role(x_demo_role), body.get("case_id"), body.get("decision"), _run())
    finally:
        con.close()


@router.post("/ops/api/try")
def try_action(body: dict, x_demo_role: str = Header(default="shopper")):
    con = _con()
    try:
        payload = body.get("payload")
        return actions.attempt(con, _role(x_demo_role), str(body.get("action")), payload, _run())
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
