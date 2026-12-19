"""Dead-end searches and the loop that repairs the catalogue behind them.

A search that finds nothing, had to relax a condition, or could not check a condition is recorded
(deduplicated by normalised conditions). Repairing one: pick frames the catalogue cannot rule out that
lack a photo tag for the missing trait (at most 20 per pass), tag them blind to catalogue labels, hold
the tags as candidates, propose each value through actions.propose_fix, then rerun the original
conditions. `fixed` only when the rerun satisfies every must and avoid; `unmet_demand` when every
possible candidate was examined and none has the trait. Nothing is ever forced to match.
"""
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from app import actions, checks, config, fakes, graph, rank, tagging, trace, verify
from app import llm as llm_mod


FIXABLE = {"pastel": "pastel", "shape_blend": "shape", "transparency": "transparency", "colour": "colour",
           "shape": "shape", "rim": "rim"}
MAX_FRAMES = 20
CONF_MIN = 0.5


def init(con):
    checks.init(con)  # the dead_ends table lives next to the other shared tables


def _norm(conds):
    return sorted((c["field"], tuple(sorted(map(str, c["values"])))) for c in conds)


def conditions_key(must, avoid, request=None):
    r = request or {}
    ctl = [r.get("size"), r.get("face_shape"), json.dumps(r.get("rx"), sort_keys=True, default=str),
           r.get("shopper_id")]
    return hashlib.sha256(json.dumps([_norm(must), _norm(avoid), ctl]).encode()).hexdigest()[:24]


def record(con, run_id, query, must, prefer, avoid, reason, request=None):
    """`request` is the whole shopper request (text, size, face_shape, rx, shopper_id) so a repair can replay it."""
    """Write or bump a dead end. Returns its id, or None when there is nothing to repair."""
    if not (must or avoid) or not reason:
        return None
    init(con)
    key = conditions_key(must, avoid, request)
    row = con.execute("SELECT id,status FROM dead_ends WHERE key=?", (key,)).fetchone()
    now = time.time()
    if row:
        status = "open" if row[1] == "fixed" else row[1]  # it happened again after a fix
        con.execute("UPDATE dead_ends SET occurrences=occurrences+1, updated=?, status=? WHERE id=?",
                    (now, status, row[0]))
        con.commit()
        return row[0]
    cur = con.execute("INSERT INTO dead_ends (ts,updated,run_id,query,conditions,key,reason,status) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      (now, now, run_id, query[:300], json.dumps({"must": must, "prefer": prefer, "avoid": avoid, "request": request}),
                       key, reason, "open"))
    con.commit()
    return cur.lastrowid


def _de(con, de_id):
    con.row_factory = sqlite3.Row
    try:
        r = con.execute("SELECT * FROM dead_ends WHERE id=?", (de_id,)).fetchone()
    finally:
        con.row_factory = None
    if not r:
        return None
    d = dict(r)
    d["cond"] = json.loads(d["conditions"])
    return d


def replay(con, de):
    """Run the shopper's whole request again through Engine.search. -> (ok, summary) or (None, None) for an
    in-memory database. ok means results came back, nothing was relaxed and nothing needs clarifying."""
    f = actions.db_file(con)
    if not f:
        return None, None
    from app.search import Engine
    req = de["cond"].get("request") or {"text": de["query"]}
    r = Engine(f).search(req.get("text") or de["query"], req.get("shopper_id"), req.get("face_shape"),
                         req.get("size"), req.get("rx"), trace_on=False)
    ok = bool(r["results"]) and not r["no_match"] and not r["relaxed"] and not r["clarify"]
    return ok, {"results": len(r["results"]), "no_match": r["no_match"], "relaxed": r["relaxed"] is not None,
                "ids": [c["product_id"] for c in r["results"][:5]]}


# ---------------------------------------------------------------- evaluation
def strict_ids(ix, must, avoid):
    """Frames that satisfy every must and avoid on their effective traits. No condition is dropped."""
    ok = ix.candidates(must, avoid)
    frames = [ix.frame(int(i)) for i in np.nonzero(ok)[0]]
    kept, _ = verify.verify(frames, must, avoid, set(ix.ids))
    return [f["product_id"] for f in kept]


def _match(ix, i, c):
    """True, False, or None when this frame has no value for the condition's trait."""
    f = c["field"]
    if f == "pastel":
        return None if np.isnan(ix.pastel[i]) else bool(ix.mask(c)[i])
    if f == "shape_blend":
        return bool(ix.mask(c)[i]) if ix.shape_photo[i] else None
    if f == "price_max":
        return bool(ix.mask(c)[i])
    if f == "material":
        return None if ix.arr["material"][i] is None and ix.mat_specific[i] is None else bool(ix.mask(c)[i])
    if f == "colour":
        return bool(ix.mask(c)[i]) if ix.colourset[i] else None
    if f in ix.arr:
        return None if ix.arr[f][i] is None else bool(ix.mask(c)[i])
    return None


def _has_photo_tag(con, pid, trait):
    return con.execute("SELECT 1 FROM tags WHERE product_id=? AND trait=? AND source!='catalogue'",
                       (pid, trait)).fetchone() is not None if actions._has(con, "tags") else False


def _examined(con, pid, trait):
    return con.execute("SELECT 1 FROM tag_candidates WHERE product_id=? AND trait=? AND source!='catalogue'",
                       (pid, trait)).fetchone() is not None


def pick_candidates(con, ix, must, avoid, query):
    """-> (fresh, examined, unfixable). Frames the catalogue cannot rule out, split by whether tagged yet."""
    qtok = set(w for w in query.lower().split() if len(w) > 2)
    fresh, examined, unfixable = [], [], 0
    for i in range(len(ix)):
        states = [(c, _match(ix, i, c)) for c in must] + [(c, None if m is None else not m)
                                                          for c in avoid for m in [_match(ix, i, c)]]
        if any(m is False for _, m in states):
            continue
        unknown = [c for c, m in states if m is None]
        if not unknown:
            continue
        if any(c["field"] not in FIXABLE for c in unknown):
            unfixable += 1
            continue
        pid = ix.ids[i]
        traits = {FIXABLE[c["field"]] for c in unknown}
        if all(_examined(con, pid, t) for t in traits):
            examined.append(i)
        elif not any(_has_photo_tag(con, pid, t) for t in traits):
            fresh.append(i)
    key = lambda i: (-len(qtok & ix.doc[i]), -float(ix.pop[i]), ix.ids[i])  # noqa: E731
    return sorted(fresh, key=key), sorted(examined, key=key), unfixable


# ----------------------------------------------------------------- tagging
def _cand_store_path(con):
    f = actions.db_file(con)
    return f + ".candidates.db" if f else ":memory:"


def tag_candidates(con, ix, idxs, llm, store=None):
    """Tag frames through app/tagging.py into a side store, then hold the rows as tag_candidates.
    Rows made by a fake model carry simulated=1, and a fake model is refused on a database that is not a demo copy."""
    sim = int(config.require_real_or_demo(con, llm))
    store = store or tagging.Store(_cand_store_path(con))
    prods = [{"product_id": ix.ids[i], "front_path": ix.rows[i].get("front_path"),
              "side_path": ix.rows[i].get("side_path"), "shape": ix.rows[i].get("shape"),
              "color": ix.rows[i].get("color"), "rim": ix.rows[i].get("rim")} for i in idxs]
    results = tagging.run(store, llm, prods, workers=4) if prods else []
    pids = [p["product_id"] for p in prods]
    for pid in pids:
        for row in store.con.execute("SELECT product_id,trait,value,confidence,source,evidence,model,image_hash,"
                                     "needs_review,created_at FROM tags WHERE product_id=?", (pid,)):
            con.execute("INSERT OR REPLACE INTO tag_candidates (product_id,trait,value,confidence,source,evidence,"
                        "model,image_hash,needs_review,created_at,simulated) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (*row, sim))
    con.commit()
    return results


def _cand(con, pid, trait):
    r = con.execute("SELECT value,confidence,needs_review,source,evidence FROM tag_candidates "
                    "WHERE product_id=? AND trait=?", (pid, trait)).fetchone()
    if not r or r[3] == "catalogue" or r[0] is None:
        return None
    try:
        ev = json.loads(r[4])
    except (TypeError, ValueError):
        ev = {}
    return {"value": r[0], "conf": r[1] or 0.0, "review": bool(r[2]), "ev": ev}


def proposals(con, pid, fields, want_blend):
    """Payloads for one examined frame: fill missing labels in `fields`, correct contradicted ones."""
    out = []
    for field in ("colour", "transparency", "pastel", "shape", "rim"):
        if field not in fields:  # only the traits this dead end is about
            continue
        c = _cand(con, pid, field)
        if not c or c["conf"] < CONF_MIN:
            continue
        cur = actions.current_value(con, pid, field)
        if field == "pastel":
            new = round(float(c["value"]), 3)
            if cur is None:
                out.append({"product_id": pid, "field": field, "new_value": new})
            continue
        new = graph.norm_catalogue(field, c["value"])
        pay = {"product_id": pid, "field": field, "new_value": new}
        if field == "shape" and want_blend:
            w = c["ev"].get("merged_weights")
            if isinstance(w, dict):
                pay["weights"] = {k: v for k, v in w.items() if v and v >= 0.1}
        if cur is None:
            out.append(pay)
        elif str(cur) != str(new):
            if field == "colour" and any(str(cur) in g and str(new) in g for g in actions.GROUPS):
                continue
            out.append(pay)
        elif "weights" in pay and len(pay["weights"]) >= 2:
            out.append(pay)  # same top shape, but the blend itself is the missing label
    return out


# ------------------------------------------------------------------ the loop
def _cost(con, run_id):
    return round(float(con.execute("SELECT COALESCE(SUM(cost_usd),0) FROM traces WHERE run_id=?", (run_id,))
                       .fetchone()[0] or 0.0), 6) if actions._has(con, "traces") else 0.0


def repair(con, de_id, guard, llm, run_id=None, emit=None, max_frames=MAX_FRAMES):
    """One repair pass on one dead end. `llm` has LLM.call_json, `guard` has Guard.check."""
    actions.init(con)
    init(con)
    emit = emit or (lambda step, info: None)
    simulated = config.require_real_or_demo(con, llm, guard)  # before any read-for-write or model call
    de = _de(con, de_id)
    if de is None:
        raise KeyError(de_id)
    if de["status"] in ("fixed", "unmet_demand"):
        emit("skipped", {"status": de["status"]})
        return {"id": de_id, "status": de["status"], "skipped": True}
    t0 = time.monotonic()
    run_id = run_id or "dead-end-%d-%s" % (de_id, trace.new_run_id())
    must, avoid = de["cond"]["must"], de["cond"]["avoid"]
    ix = rank.Index(con)
    before_ids = strict_ids(ix, must, avoid)
    before = {"count": len(before_ids), "ids": before_ids[:10]}
    emit("search_before", {"query": de["query"], "frames_meeting_every_condition": before["count"]})
    if before_ids:
        ok, rp = replay(con, de)
        if ok is False:
            return _finish(con, de, run_id, "still_open",
                           "frames meet the conditions but the shopper's full request still fails (%s); needs a person"
                           % json.dumps(rp), before, before, [], [], 0, t0, emit, False)
        return _finish(con, de, run_id, "fixed", "already satisfied by the current catalogue", before, before,
                       [], [], 0, t0, emit, False)
    fresh, examined, unfixable = pick_candidates(con, ix, must, avoid, de["query"])
    batch = fresh[:max_frames]
    emit("candidates", {"fresh": len(fresh), "examined_before": len(examined), "this_pass": len(batch),
                        "cannot_repair_here": unfixable,
                        "frames": [ix.ids[i] for i in batch]})
    if batch:
        res = tag_candidates(con, ix, batch, llm)
        st = {}
        for r in res:
            st[r["status"]] = st.get(r["status"], 0) + 1
        emit("tag", {"statuses": st, "model": getattr(llm, "label", "real client")})
        tagged_ok = st.get("ok", 0) + st.get("skipped", 0)
        if any(r.get("error") == "ModelUnavailable" for r in res):
            emit("model_unavailable", {"why": "the model session is missing or expired; nothing was changed"})
            return {"id": de_id, "status": "model_unavailable", "skipped": True,
                    "why": "Model unavailable: log in to AWS (aws login --profile hackathon) and run again"}
    else:
        tagged_ok = 0
    if batch and tagged_ok == 0:  # nothing could be looked at: retryable, never "we don't stock this"
        return _finish(con, de, run_id, "still_open",
                       "no candidate frame could be tagged (no usable photos or the model made no calls); try again",
                       before, before, [], batch, unfixable, t0, emit, simulated)
    fields = {FIXABLE[c["field"]] for c in must + avoid if c["field"] in FIXABLE} | \
             {c["field"] for c in must + avoid if c["field"] in FIXABLE}
    want_blend = any(c["field"] == "shape_blend" for c in must)
    outcomes = []
    for i in batch + examined:
        pid = ix.ids[i]
        for pay in proposals(con, pid, fields, want_blend):
            r = actions.propose_fix(con, "agent", pay, run_id, guard, source="dead_end:%d" % de_id,
                                     simulated=simulated)
            outcomes.append({"product_id": pid, "field": pay["field"], "value": pay["new_value"],
                             "outcome": r["outcome"], "tier": r["tier"], "fix_id": r.get("fix_id"),
                             "reason": (r["reasons"] or [""])[-1]})
            emit("propose", outcomes[-1])
    ix2 = rank.Index(con)
    after_ids = strict_ids(ix2, must, avoid)
    after = {"count": len(after_ids), "ids": after_ids[:10]}
    ok, rp = replay(con, de)
    if rp is not None:
        after["replay"] = rp
    if ok is False:
        after_ids = []  # the frames exist but the shopper's whole request still fails: not fixed
    emit("rerun", {"query": de["query"], "frames_meeting_every_condition": after["count"]})
    count = lambda *o: sum(x["outcome"] in o for x in outcomes)  # noqa: E731
    remaining = len(fresh) - len(batch)
    if after_ids:
        status, why = "fixed", "%d published, rerun finds %d frames meeting every condition" % (
            count("published"), len(after_ids))
    elif count("queued"):
        status, why = "still_open", "%d fixes wait for a person (guard unavailable or evidence not strong enough)" % \
                      count("queued")
    elif count("blocked_by_staging", "denied"):
        status, why = "still_open", "fix blocked: %s" % next(
            x["reason"] for x in outcomes if x["outcome"] in ("blocked_by_staging", "denied"))
    elif count("replay"):
        status, why = "still_open", "earlier fixes for this were rolled back, rejected or blocked; not re-applied"
    elif batch and tagged_ok < len(batch):
        status, why = "still_open", "%d of %d candidate frames could not be tagged; run again" % (
            len(batch) - tagged_ok, len(batch))
    elif remaining > 0:
        status, why = "still_open", "examined %d of %d candidate frames, none has it yet; run again" % (
            len(batch), len(fresh))
    elif batch or examined:
        status, why = "unmet_demand", "examined %d candidate frames by photo; none has it (we don't stock this)" % (
            len(batch) + len(examined))
    else:
        status, why = "unmet_demand", "no frame in the catalogue can meet every condition"
    return _finish(con, de, run_id, status, why, before, after, outcomes, batch, unfixable, t0, emit, simulated)


def _finish(con, de, run_id, status, why, before, after, outcomes, batch, unfixable, t0, emit, simulated=False):
    report = {"run_id": run_id, "why": why, "outcomes": outcomes, "examined": len(batch),
              "published": [o for o in outcomes if o["outcome"] == "published"],
              "queued": [o for o in outcomes if o["outcome"] == "queued"],
              "blocked": [o for o in outcomes if o["outcome"] in ("blocked_by_staging", "denied")],
              "cost_usd": _cost(con, run_id), "seconds": round(time.monotonic() - t0, 2),
              "cannot_repair_here": unfixable, "simulated": bool(simulated)}
    con.execute("UPDATE dead_ends SET status=?, before=?, after=?, report=?, updated=?, note=?, simulated=? WHERE id=?",
                (status, json.dumps(before), json.dumps(after), json.dumps(report), time.time(), why,
                 int(bool(simulated)), de["id"]))
    con.commit()
    if status == "fixed":
        _activate_cases(con, de, report["published"], after["ids"])
    emit("verdict", {"status": status, "simulated": bool(simulated), "why": why, "cost_usd": report["cost_usd"], "seconds": report["seconds"]})
    return {"id": de["id"], "status": status, "why": why, "before": before, "after": after, "report": report}


def _activate_cases(con, de, published, after_ids):
    """A fixed dead end protects itself: each repaired frame must stay in the results."""
    checks.init(con)
    note = "dead_end:%d" % de["id"]
    have = {r[0] for r in con.execute("SELECT product_id FROM search_cases WHERE note=? AND status='active'", (note,))}
    for o in published:
        if o["product_id"] in after_ids and o["product_id"] not in have:
            have.add(o["product_id"])
            con.execute("INSERT INTO search_cases (ts,query,conditions,product_id,expect,status,run_id,note,fix_id) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (time.time(), de["query"], json.dumps(de["cond"]), o["product_id"], "present", "active",
                         de["run_id"], note, o["fix_id"]))
    con.commit()


def recheck(con, de_id):
    """After an approval or a rollback: does the original search still succeed? Updates status."""
    init(con)
    de = _de(con, de_id)
    if de is None:
        return None
    ix = rank.Index(con)
    ids = strict_ids(ix, de["cond"]["must"], de["cond"]["avoid"])
    if ids and de["status"] in ("still_open", "open"):
        pub = [dict(zip(("product_id", "fix_id"), r)) for r in con.execute(
            "SELECT product_id,id FROM fixes WHERE source=? AND status='published'", ("dead_end:%d" % de_id,))]
        con.execute("UPDATE dead_ends SET status='fixed', after=?, updated=?, note=? WHERE id=?",
                    (json.dumps({"count": len(ids), "ids": ids[:10]}), time.time(),
                     "fixed after a reviewer approved the queued fixes", de_id))
        con.commit()
        _activate_cases(con, de, pub, ids)
        return "fixed"
    if not ids and de["status"] == "fixed":
        con.execute("UPDATE dead_ends SET status='open', after=?, updated=?, note=? WHERE id=?",
                    (json.dumps({"count": 0, "ids": []}), time.time(), "a fix was rolled back, dead end is open again",
                     de_id))
        con.commit()
        return "open"
    return de["status"]


def recheck_for_source(con, source):
    if isinstance(source, str) and source.startswith("dead_end:"):
        try:
            return recheck(con, int(source.split(":", 1)[1]))
        except ValueError:
            return None
    return None


def make_llm(db_path, run_id, live=False):
    """Fake pixel-based tagger unless live=True. live=True is the configured provider (Bedrock by default),
    with the spend cap applied; raises ModelUnavailable if there is no session. It never falls back to the fake."""
    if not live:
        return fakes.PixelVision()
    return llm_mod.ensure_available(llm_mod.make_llm(db_path, run_id=run_id))


def make_guard(db_path, run_id, live=False):
    if not live:
        return fakes.FakeGuard()
    from app.guard import Guard
    return Guard(db_path=db_path, run_id=run_id)
