"""Dead-end searches and the loop that repairs the catalogue behind them.

A search that finds nothing, had to relax a condition, or could not check a condition is recorded
(deduplicated by normalised conditions). Repairing one: pick frames the catalogue cannot rule out that
lack a photo tag for the missing trait (at most 20 per pass), tag them blind to catalogue labels, hold
the tags as candidates, propose each value through actions.propose_fix, then rerun the original
conditions. `fixed` only when the rerun recovers exact matches; `unmet_demand` when every
possible candidate was examined and none has the trait. Nothing is ever forced to match.
"""
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from app import actions, checks, config, fakes, graph, policy, rank, tagging, trace, verify
from app import llm as llm_mod


FIXABLE = {"pastel": "pastel", "shape_blend": "shape", "transparency": "transparency", "colour": "colour",
           "shape": "shape", "rim": "rim"}
MAX_FRAMES = 20
THIN_EXACT = 2  # at most this many exact frames still counts as a thin catalogue worth a near-miss recheck
CONF_MIN = 0.5


EVENTS_DDL = "CREATE TABLE IF NOT EXISTS repair_events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, event TEXT, detail TEXT)"
MAX_RETRIES = 2


def init(con):
    checks.init(con)  # the dead_ends table lives next to the other shared tables
    con.execute(EVENTS_DDL)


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
    return ok, {"exact_count": r.get("exact_count", 0) if ok else 0,
                "results": len(r["results"]), "no_match": r["no_match"], "relaxed": r["relaxed"] is not None,
                "ids": [c["product_id"] for c in r["results"][:5]],
                "frames": [c["product_id"] for c in r["results"][:10] if not c.get("close_match")]}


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
        # Recheck a photo near miss when its evidence was below the normal
        # confidence floor or disagrees with the effective catalogue trait.
        # The existing tag remains authoritative until the ordinary guard and
        # staging path accepts a correction.
        frame_traits = ix.traits[i]
        false_states = [(c, matched) for c, matched in states if matched is False]
        unknown_states = [(c, matched) for c, matched in states if matched is None]
        recheck_states = false_states + [(c, matched) for c, matched in unknown_states
                                         if c["field"] == "shape_blend"]
        near_miss = bool(false_states) and all(
            c["field"] in FIXABLE and _has_photo_tag(con, ix.ids[i], FIXABLE[c["field"]]) and
            ((frame_traits.get(FIXABLE[c["field"]]) or {}).get("photo_alt") is not None or
             (frame_traits.get(FIXABLE[c["field"]]) or {}).get("confidence", 1.0) < graph.PHOTO_MIN_CONF or
             (c["field"] == "pastel" and not np.isnan(ix.pastel[i]) and
              abs(float(ix.pastel[i]) - 0.5) <= 0.18 and float(ix.pastel_conf[i]) <= 0.85) or
             (c["field"] == "shape_blend" and (frame_traits.get("shape") or {}).get("photo_alt") is not None))
            for c, _ in recheck_states
        ) or (bool(recheck_states) and not false_states and all(
            c["field"] == "shape_blend" and _has_photo_tag(con, ix.ids[i], "shape") and
            ((frame_traits.get("shape") or {}).get("photo_alt") is not None or
             (frame_traits.get("shape") or {}).get("confidence", 1.0) < graph.PHOTO_MIN_CONF)
            for c, _ in recheck_states
        ))
        if any(m is False for _, m in states) and not near_miss:
            continue
        unknown = [c for c, m in states if m is None]
        if not unknown and not near_miss:
            continue
        if any(c["field"] not in FIXABLE for c in unknown):
            unfixable += 1
            continue
        pid = ix.ids[i]
        traits = {FIXABLE[c["field"]] for c in unknown}
        disputed = {FIXABLE[c["field"]] for c, _ in false_states if near_miss and c["field"] in FIXABLE}
        target_traits = traits | disputed
        if target_traits and all(_examined(con, pid, t) for t in target_traits):
            examined.append(i)
        elif near_miss or not any(_has_photo_tag(con, pid, t) for t in traits):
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
    # A single worker makes the daily spend reservation sequential and reliable.
    results = tagging.run(store, llm, prods, workers=1) if prods else []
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
            else:
                old = float(cur)
                if (old < 0.5) != (new < 0.5) and abs(old - new) >= 0.1:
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


def _matches(con, de, ids):
    # A replay can drop an unchecked condition, so keep the strict count as an upper bound.
    result = {"count": len(ids), "ids": ids[:10]}
    _, rp = replay(con, de)
    if rp is not None:
        result["replay"] = rp
        result["count"] = min(len(ids), rp["exact_count"])
        if result["count"] < len(ids):
            result["ids"] = [pid for pid in rp["frames"] if pid in ids][:result["count"]]
    return result


def _recovered(before, after):
    return after > before and (before == 0 or after >= THIN_EXACT)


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
    before = _matches(con, de, before_ids)
    emit("search_before", {"query": de["query"], "frames_meeting_every_condition": before["count"]})
    if before["count"] > THIN_EXACT:
        return _finish(con, de, run_id, "not_recovered", "already satisfied by the current catalogue", before, before,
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
    after = _matches(con, de, after_ids)
    emit("rerun", {"query": de["query"], "frames_meeting_every_condition": after["count"]})
    count = lambda *o: sum(x["outcome"] in o for x in outcomes)  # noqa: E731
    remaining = len(fresh) - len(batch)
    if _recovered(before["count"], after["count"]):
        status, why = "fixed", "%d published, rerun finds %d frames meeting every condition" % (
            count("published"), after["count"])
    elif before["count"] or after_ids:
        status, why = "not_recovered", "exact matches: %d before, %d after" % (before["count"], after["count"])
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
    cases = []
    if status == "fixed":
        cases = _activate_cases(con, de, report["published"], after["ids"])
        for c in cases:
            emit("case", c)
    emit("verdict", {"status": status, "simulated": bool(simulated), "why": why, "cost_usd": report["cost_usd"], "seconds": report["seconds"]})
    return {"id": de["id"], "status": status, "why": why, "before": before, "after": after, "report": report,
            "cases": cases}


def _activate_cases(con, de, published, after_ids):
    """A fixed dead end protects itself. The expected frames are the repaired frames that actually appeared in a
    replay of the shopper's whole request (not the strict candidates, which ignore size, face shape and rx). Each
    new case is run once straight away; one that fails is left `open` instead of blocking later publishes.
    -> [{case_id, product_id, passed}]"""
    checks.init(con)
    note = "dead_end:%d" % de["id"]
    have = {r[0] for r in con.execute("SELECT product_id FROM search_cases WHERE note=? AND status IN ('active','open')",
                                      (note,))}
    ok, rp = replay(con, de)
    if ok is False:
        return []  # the whole request still fails, so there is nothing true to protect
    appeared = rp["frames"] if rp else list(after_ids)  # an in-memory database cannot replay: strict ids instead
    want = [o for o in published if o["product_id"] in appeared]
    if not want and published and appeared:
        want = [{"product_id": appeared[0], "fix_id": published[0]["fix_id"]}]  # the repair worked, a neighbour shows it
    eng = checks._engine(con)
    out = []
    for o in want:
        if o["product_id"] in have:
            continue
        have.add(o["product_id"])
        cur = con.execute("INSERT INTO search_cases (ts,query,conditions,product_id,expect,status,run_id,note,fix_id) "
                          "VALUES (?,?,?,?,?,?,?,?,?)",
                          (time.time(), de["query"], json.dumps(de["cond"]), o["product_id"], "present", "active",
                           de["run_id"], note, o["fix_id"]))
        case = {"id": cur.lastrowid, "query": de["query"], "conditions": json.dumps(de["cond"]),
                "product_id": o["product_id"], "expect": "present"}
        passed = checks.evaluate_case(eng, case)
        con.execute("UPDATE search_cases SET last_result=?, last_run=?, status=? WHERE id=?",
                    (int(passed), time.time(), "active" if passed else "open", case["id"]))
        out.append({"case_id": case["id"], "product_id": o["product_id"], "passed": passed})
    con.commit()
    return out


def recheck(con, de_id):
    """After an approval or a rollback: does the original search still succeed? Updates status."""
    init(con)
    de = _de(con, de_id)
    if de is None:
        return None
    ix = rank.Index(con)
    ids = strict_ids(ix, de["cond"]["must"], de["cond"]["avoid"])
    if ids and de["status"] in ("still_open", "open", "not_recovered"):
        after = _matches(con, de, ids)
        before = json.loads(de["before"] or "{}").get("count", 0)
        if not _recovered(before, after["count"]):
            con.execute("UPDATE dead_ends SET status='not_recovered', after=?, updated=?, note=? WHERE id=?",
                        (json.dumps(after), time.time(), "exact matches: %d before, %d after" % (before, after["count"]),
                         de_id))
            con.commit()
            return "not_recovered"
        pub = [dict(zip(("product_id", "fix_id"), r)) for r in con.execute(
            "SELECT product_id,id FROM fixes WHERE source=? AND status='published'", ("dead_end:%d" % de_id,))]
        con.execute("UPDATE dead_ends SET status='fixed', after=?, updated=?, note=? WHERE id=?",
                    (json.dumps(after), time.time(),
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


# ------------------------------------------------- staging refuses a conflicting correction
def fingerprint(con):
    """Hash of everything a correction can change in the live catalogue: products, tags, corrected_to edges,
    published fixes and regression cases."""
    h = hashlib.sha256()
    for sql in ("SELECT * FROM products ORDER BY product_id",
                "SELECT * FROM edges WHERE rel='corrected_to' ORDER BY id",
                "SELECT * FROM regression_cases ORDER BY id",
                "SELECT id,product_id,field,new_value,status FROM fixes ORDER BY id"):
        try:
            h.update(json.dumps(con.execute(sql).fetchall(), default=str).encode())
        except sqlite3.Error:
            h.update(b"-")
    if actions._has(con, "tags"):
        h.update(json.dumps(con.execute("SELECT * FROM tags ORDER BY product_id,trait").fetchall(), default=str).encode())
    return h.hexdigest()[:16]


def break_case(con, case_id):
    """Stage a correction that contradicts an active case (flip a trait the case asks for on its expected frame)
    and report whether staging refuses it. Nothing is published, so the live catalogue is left as it was.
    -> {rejected, case_id, frame_id, field, new_value, assertion, expected, got, before, after}"""
    init(con)
    actions.init(con)
    row = con.execute("SELECT id,query,conditions,product_id,expect FROM search_cases WHERE id=? AND status='active'",
                      (case_id,)).fetchone()
    if not row:
        raise KeyError("no active case %s" % case_id)
    case = dict(zip(["id", "query", "conditions", "product_id", "expect"], row))
    cond = json.loads(case["conditions"] or "{}")
    pid = case["product_id"]
    before = fingerprint(con)
    tried = []
    for c in cond.get("must") or []:
        field = c["field"]
        if field not in policy.VOCAB:
            continue
        cur = actions.current_value(con, pid, field)
        for new in sorted(policy.VOCAB[field] - set(map(str, c["values"])) - {str(cur)}):
            fix = {"product_id": pid, "field": field, "new_value": new, "weights": None}
            st = actions.staging_copy(con)
            try:
                actions._edges_for(st, fix, "staging")
                ok_case, detail = checks.explain_case(checks._engine(st), case)
            finally:
                st.close()
            tried.append((field, new))
            if not ok_case:
                ok, bad, _ = actions.stage_and_check(con, fix, "staging")
                key = "case:search:%d" % case["id"]
                rejected = (not ok) and key in bad
                return {"rejected": rejected, "case_id": case["id"], "frame_id": pid, "field": field,
                        "new_value": new, "failed_checks": bad, "expected": detail["expected"],
                        "got": detail["got"],
                        "assertion": "case %d failed: frame %s expected %s, got %s (after setting %s to %r)" % (
                            case["id"], pid, detail["expected"], detail["got"], field, new),
                        "before": before, "after": fingerprint(con)}
    raise ValueError("no trait flip on %s breaks case %s (tried %s)" % (pid, case_id, tried[:6]))


# ------------------------------------------------------------ automatic worker
def _request_key(de):
    r = de["cond"].get("request") or {}
    text = " ".join(sorted((r.get("text") or de["query"] or "").lower().split()))
    return json.dumps([text, r.get("size"), r.get("face_shape"), r.get("rx"), r.get("shopper_id")],
                      sort_keys=True, default=str)


def _event(con, event, detail=None):
    con.execute("INSERT INTO repair_events (ts,event,detail) VALUES (?,?,?)",
                (time.time(), event, json.dumps(detail, default=str)))
    con.commit()


def run_once(db, live=False, llm=None, guard=None, budget=None, max_retries=MAX_RETRIES, out=print):
    """One bounded pass over the open dead ends. Same normalised request: repaired once, the rest marked
    `duplicate`. Each dead end gets 1 try plus `max_retries` more across passes, then `retries_exhausted`.
    Stops with a `budget_exhausted` event once today's repair spend reaches the daily budget; search is never
    involved, so it keeps working. -> {"handled": [...], "stopped": reason or None}"""
    budget = llm_mod.REPAIR_DAILY_BUDGET_USD if budget is None else budget
    con = sqlite3.connect(db)
    handled, stopped = [], None
    try:
        actions.init(con)
        init(con)
        ids = [r[0] for r in con.execute("SELECT id FROM dead_ends WHERE status IN ('open','still_open') "
                                         "ORDER BY occurrences DESC, id")]
        seen = {}
        for de_id in ids:
            de = _de(con, de_id)
            k = _request_key(de)
            if k in seen:
                con.execute("UPDATE dead_ends SET status='duplicate', note=?, updated=? WHERE id=?",
                            ("same request as dead end #%d" % seen[k], time.time(), de_id))
                con.commit()
                handled.append({"id": de_id, "status": "duplicate"})
                continue
            seen[k] = de_id
            if (de.get("attempts") or 0) >= 1 + max_retries:
                con.execute("UPDATE dead_ends SET status='retries_exhausted', note=?, updated=? WHERE id=?",
                            ("gave up after %d tries; needs a person" % (1 + max_retries), time.time(), de_id))
                con.commit()
                handled.append({"id": de_id, "status": "retries_exhausted"})
                continue
            spent = llm_mod.repair_spent_today(con)
            if spent >= budget:
                _event(con, "budget_exhausted", {"spent_usd": round(spent, 4), "budget_usd": budget, "next": de_id})
                out("budget_exhausted: spent $%.4f of $%.2f today; stopping" % (spent, budget))
                stopped = "budget_exhausted"
                break
            con.execute("UPDATE dead_ends SET attempts=COALESCE(attempts,0)+1 WHERE id=?", (de_id,))
            con.commit()
            run_id = "dead-end-%d-%s" % (de_id, trace.new_run_id())
            try:
                worker_llm = llm or make_llm(db, run_id, live)
                worker_guard = guard or make_guard(db, run_id, live)
                if hasattr(worker_llm, "repair_budget"):
                    worker_llm.repair_budget = budget
                if hasattr(worker_guard, "repair_budget"):
                    worker_guard.repair_budget = budget
                res = repair(con, de_id, worker_guard, worker_llm, run_id=run_id)
            except config.SimulatedRefused as e:
                _event(con, "refused", {"id": de_id, "why": str(e)})
                stopped = "refused"
                break
            handled.append({"id": de_id, "status": res["status"]})
            if res["status"] == "model_unavailable":
                _event(con, "model_unavailable", {"id": de_id})
                stopped = "model_unavailable"
                break
        return {"handled": handled, "stopped": stopped}
    finally:
        con.close()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--watch", action="store_true", help="repeat every --every seconds until the budget runs out")
    ap.add_argument("--live", action="store_true", help="use the real model clients (spends money)")
    ap.add_argument("--every", type=float, default=60.0)
    ap.add_argument("--budget", type=float, default=None, help="daily repair budget in USD")
    a = ap.parse_args(argv)
    while True:
        try:
            res = run_once(a.db, a.live, budget=a.budget)
        except config.SimulatedRefused as e:
            print("Refused: %s" % e)
            return 2
        print(json.dumps(res))
        if not a.watch or res["stopped"]:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
