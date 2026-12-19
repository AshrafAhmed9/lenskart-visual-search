"""The only code path that writes catalogue corrections.

Order: policy, evidence check (rebuilt from the tags table, never trusted from the
request), guard model, staging copy + regression check, publish. A published fix
is an active `corrected_to` edge in the graph; catalogue rows are never edited.
Every attempt, denials and replays included, lands in `actions` and in the trace.
"""
import hashlib
import json
import sqlite3
import time

from app import checks, config, graph, policy, trace
from app.guard import Guard

DDL = """
CREATE TABLE IF NOT EXISTS actions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, run_id TEXT, role TEXT, action TEXT,
  product_id TEXT, field TEXT, payload_hash TEXT, payload TEXT, decision TEXT, tier INTEGER,
  reasons TEXT, outcome TEXT, fix_id INTEGER
);
CREATE TABLE IF NOT EXISTS fixes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, run_id TEXT, product_id TEXT, field TEXT,
  old_value TEXT, new_value TEXT, payload_hash TEXT, status TEXT, tier INTEGER,
  evidence TEXT, guard TEXT, note TEXT, edge_id INTEGER, proposer TEXT, decided_by TEXT,
  reasons TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS regression_cases (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, product_id TEXT, field TEXT, expected TEXT,
  fix_id INTEGER, source TEXT, active INTEGER DEFAULT 1
);
"""
TERMINAL = ("published", "rolled_back", "rejected", "blocked")
MIN_CONF = 0.8
GROUPS = [{"gold", "yellow", "orange", "brown", "tortoise"}, {"clear", "white", "grey", "silver", "gunmetal"},
          {"black", "grey", "gunmetal"}, {"pink", "red", "purple"}, {"blue", "purple"}]


CANDIDATES_DDL = """
CREATE TABLE IF NOT EXISTS tag_candidates (
  product_id TEXT, trait TEXT, value TEXT, confidence REAL, source TEXT, evidence TEXT,
  model TEXT, image_hash TEXT, needs_review INTEGER, created_at REAL,
  PRIMARY KEY (product_id, trait)
);
"""


def init(con):
    con.executescript(DDL)
    con.executescript(CANDIDATES_DDL)
    cols = {r[1] for r in con.execute("PRAGMA table_info(fixes)")}
    for c in ("weights", "edge_ids"):
        if c not in cols:
            con.execute("ALTER TABLE fixes ADD COLUMN %s TEXT" % c)
    if "simulated" not in cols:
        con.execute("ALTER TABLE fixes ADD COLUMN simulated INTEGER DEFAULT 0")
    tc = {r[1] for r in con.execute("PRAGMA table_info(tag_candidates)")}
    if "simulated" not in tc:
        con.execute("ALTER TABLE tag_candidates ADD COLUMN simulated INTEGER DEFAULT 0")
    trace.init(con)
    graph.init(con)
    checks.init(con)


def canon_hash(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def fix_hash(product_id, field, old_value, new_value, evidence):
    return canon_hash({"p": product_id, "f": field, "old": old_value, "new": new_value, "ev": evidence})


def _j(x):
    return json.dumps(x, default=str, ensure_ascii=False)


def _l(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ evidence
def _top(w):
    return max(w, key=w.get) if isinstance(w, dict) and w else None


def server_evidence(con, pid, field, new):
    """Votes for/against `new`, rebuilt from the photo tags table."""
    r = None
    for table in ("tags", "tag_candidates"):  # photo tags first, then tags held back during a dead-end repair
        if _has(con, table):
            r = con.execute("SELECT value,confidence,needs_review,source,evidence FROM %s WHERE product_id=? AND trait=?"
                            % table, (pid, field)).fetchone()
            if r and r[3] != "catalogue":
                break
    out = {"signals": [], "agree": 0, "disagree": 0, "merged": None, "simulated": False}
    if not r or r[3] == "catalogue":
        return out
    ev = _l(r[4]) or {}
    out["simulated"] = bool(ev.get("simulated"))
    out["merged"] = {"value": r[0], "confidence": r[1], "needs_review": bool(r[2]), "rule": ev.get("rule")}
    if field == "shape":
        out["merged"]["weights"] = ev.get("merged_weights")
    hashes, seen = ev.get("image_hashes") or {}, set()
    # two views can only count as two when both photos are hashed and differ; legacy rows without hashes go to a person
    out["unhashed_pair"] = isinstance(ev.get("front"), dict) and isinstance(ev.get("side"), dict) \
        and not (hashes.get("front") and hashes.get("side"))
    for name in ("front", "side"):
        v = ev.get(name)
        if not isinstance(v, dict):
            continue
        if hashes.get(name) and hashes[name] in seen:
            continue  # the same photo twice counts once
        seen.add(hashes.get(name))
        conf = v.get("confidence") or 0
        if field == "shape":
            val = _top(v.get("weights"))
        else:
            val = v.get("value")
        if field == "pastel":
            try:
                ok = abs(float(val) - float(new)) <= 0.25
            except (TypeError, ValueError):
                continue
        else:
            ok = graph.norm_catalogue(field, val) == new
        vote = "agree" if ok and conf >= 0.6 else "disagree" if not ok and conf >= 0.5 else "none"
        out["signals"].append({"name": name, "value": val, "confidence": conf, "vote": vote})
    pix = ev.get("pixels") or {}
    pf = pix.get("front") if isinstance(pix, dict) else None
    if isinstance(pf, dict) and pf.get("ok"):
        if field == "colour" and pf.get("colour_family") == new:
            out["signals"].append({"name": "pixels", "value": pf.get("colour_family"), "confidence": 1, "vote": "agree"})
        elif field == "pastel" and pf.get("pastel") is not None:
            ok = abs(float(pf["pastel"]) - float(new)) <= 0.3
            out["signals"].append({"name": "pixels", "value": pf["pastel"], "confidence": 1,
                                   "vote": "agree" if ok else "none"})
    out["agree"] = sum(s["vote"] == "agree" for s in out["signals"])
    out["disagree"] = sum(s["vote"] == "disagree" for s in out["signals"])
    return out


def evidence_tier(ev, new, field):
    """-> (tier, reasons). Tier 1 only when two signals (photo views or a view plus pixels) agree and nothing disagrees."""
    m = ev["merged"]
    if not m:
        return 2, ["no photo tag evidence on the server for this field"]
    if field == "pastel":
        try:
            same = abs(float(m["value"]) - float(new)) <= 0.25
        except (TypeError, ValueError):
            same = False
    else:
        same = graph.norm_catalogue(field, m["value"]) == new
    if not same:
        return 2, ["photo tag says %r, not the proposed value" % (m["value"],)]
    if ev.get("unhashed_pair"):
        return 2, ["photo hashes missing, can't show the two views are different photos"]
    if ev["disagree"]:
        return 2, ["a photo view disagrees with the proposed value"]
    if ev["agree"] < 2:
        return 2, ["only %d signal agrees, two needed" % ev["agree"]]
    if m["needs_review"] or (m["confidence"] or 0) < MIN_CONF:
        return 2, ["merged confidence %.2f is under %.2f or flagged for review" % (m["confidence"] or 0, MIN_CONF)]
    return 1, ["%d signals (photo views or pixels) agree, merged confidence %.2f" % (ev["agree"], m["confidence"])]


# ------------------------------------------------------------------- helpers
def _has(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def db_file(con):
    """Path of the main database file, or None for an in-memory one."""
    for _, name, path in con.execute("PRAGMA database_list"):
        if name == "main":
            return path or None
    return None


def product_exists(con, pid):
    return con.execute("SELECT 1 FROM products WHERE product_id=?", (pid,)).fetchone() is not None


def cat_value(con, pid, field):
    """What the raw catalogue row says, in tagger vocabulary."""
    cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
    r = con.execute("SELECT * FROM products WHERE product_id=?", (pid,)).fetchone()
    if r is None:
        return None
    row = dict(zip(cols, r))
    if field == "colour":
        return graph.norm_catalogue("colour", row.get("color"))
    if field == "shape":
        return graph.norm_catalogue("shape", row.get("shape"))
    if field == "rim":
        return graph.norm_catalogue("rim", row.get("rim"))
    if field == "transparency":
        return "transparent" if graph.norm_catalogue("colour", row.get("color")) == "clear" else None
    return None


def current_blend(con, pid):
    """Weights of the newest active published shape blend for this frame, or None."""
    for e in graph.neighbors(con, "frame:" + pid, "corrected_to"):
        name, val = graph.split_trait(e["dst"])
        if name == "shape_blend":
            return graph.decode_blend(val)
        if name == "shape":
            return None
    return None


def current_value(con, pid, field):
    """Published state: newest active correction, else the raw catalogue value (photo tags are not applied)."""
    for e in graph.neighbors(con, "frame:" + pid, "corrected_to"):
        name, val = graph.split_trait(e["dst"])
        if name == field:
            return val
    return cat_value(con, pid, field)


def writes_in_run(con, run_id):
    return con.execute("SELECT COUNT(*) FROM actions WHERE run_id=? AND outcome='published'", (run_id,)).fetchone()[0]


def audit(con, run_id, role, action, payload, result, outcome, fix_id=None, t0=None):
    payload = payload if isinstance(payload, dict) else {"raw": str(payload)[:200]}
    pid, field = payload.get("product_id"), payload.get("field")
    con.execute("INSERT INTO actions (ts,run_id,role,action,product_id,field,payload_hash,payload,decision,tier,"
                "reasons,outcome,fix_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), run_id, role, action, pid if isinstance(pid, str) else str(pid)[:80],
                 field if isinstance(field, str) else str(field)[:40], canon_hash(payload), _j(payload)[:4000],
                 result["decision"], result["tier"], _j(result["reasons"]), outcome, fix_id))
    con.commit()
    trace.step(con, run_id, "action:" + str(action), {"role": role, "product_id": pid, "field": field},
               {"outcome": outcome, "tier": result["tier"], "reasons": result["reasons"], "fix_id": fix_id},
               (time.monotonic() - t0) * 1000 if t0 else 0, verdict=result["decision"])
    return {**result, "outcome": outcome, "fix_id": fix_id}


# ---------------------------------------------------------------- regression
def _exact_cases(con):
    # A close match can still be in the top ten. Repaired searches require an exact hit.
    from app import deadends
    rows = con.execute("SELECT id,query,conditions,product_id FROM search_cases "
                       "WHERE status='active' AND expect='present' AND note LIKE 'dead_end:%'").fetchall()
    if not rows:
        return {}
    eng = checks._engine(con)
    result = {}
    for cid, query, conditions, pid in rows:
        ok, replay = deadends.replay(con, {"query": query, "cond": json.loads(conditions)}, eng)
        result["case:search:%d" % cid] = ok and pid in replay["frames"]
    return result


HOOKS = [checks.search_checks, _exact_cases]  # callables(con) -> {check_name: bool}, run on live and staging copies


CRASHED = "crashed:"  # prefix of a check key whose hook raised


def run_checks(con):
    res = {}
    for pid, field, exp in con.execute("SELECT product_id,field,expected FROM regression_cases WHERE active=1"):
        res["case:%s:%s" % (pid, field)] = str(current_value(con, pid, field)) == str(exp)
    for h in HOOKS:
        try:
            res.update(h(con))
        except Exception:
            res[CRASHED + getattr(h, "__name__", "?")] = False
    return res


def staging_copy(con):
    dst = sqlite3.connect(":memory:")
    con.commit()
    con.backup(dst)
    return dst


def _edges_for(con, fix, source, commit=True):
    """Write the corrected_to edge(s) for a fix; a shape fix with weights also stores its blend."""
    ids = [graph.add_edge(con, "frame:" + fix["product_id"], "corrected_to",
                          graph.trait_node(fix["field"], fix["new_value"]), 1.0, source, commit)]
    w = _l(fix.get("weights")) if fix.get("weights") else None
    if fix["field"] == "shape" and w and len(w) >= 2:
        ids.append(graph.add_edge(con, "frame:" + fix["product_id"], "corrected_to",
                                  graph.trait_node("shape_blend", graph.encode_blend(w)), 1.0, source, commit))
    return ids


def stage_and_check(con, fix, source):
    """Apply in a copy, compare checks before and after. -> (ok, newly_failing, already_failing)."""
    before = run_checks(con)
    st = staging_copy(con)
    try:
        _edges_for(st, fix, source)
        after = run_checks(st)
    finally:
        st.close()
    bad = sorted(k for k, v in before.items() if v and not after.get(k, False))
    # a check that crashed, before or after staging, can't vouch for the change: block
    bad += sorted(k for k in set(before) | set(after) if k.startswith(CRASHED))
    already = sorted(k for k, v in before.items() if not v and not k.startswith(CRASHED))
    return not bad, bad, already


def _publish(con, fix, source, reviewer=None, review=None):
    """Edges, fix status and regression case in one transaction. The fix's state is rechecked first, so a fix
    that was published, rejected, blocked or rolled back in the meantime is not applied again. -> True if published."""
    con.commit()
    try:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT status FROM fixes WHERE id=?", (fix["id"],)).fetchone()
        if not row or row[0] in ("published", "rejected", "blocked", "rolled_back"):
            con.rollback()
            return False
        # Measure the change under the same write lock as the publish. A concurrent
        # reviewer must not get credit for another fix's recovery.
        de = None
        if reviewer and review is not None:
            from app import deadends
            de = deadends.for_source(con, fix["source"])
            if de:
                before = deadends.snapshot(con, de)
        ids = _edges_for(con, fix, "fix:%s" % fix["id"], commit=False)
        con.execute("UPDATE fixes SET status='published', edge_id=?, edge_ids=?, decided_by=? WHERE id=?",
                    (ids[0], _j(ids), reviewer, fix["id"]))
        con.execute("INSERT INTO regression_cases (ts,product_id,field,expected,fix_id,source) VALUES (?,?,?,?,?,?)",
                    (time.time(), fix["product_id"], fix["field"], fix["new_value"], fix["id"], source))
        if de:
            review.update(deadends.review_close(con, de, before, fix))
        con.commit()
    except Exception:
        con.rollback()
        raise
    try:
        checks.activate_passing(con, fix["product_id"], fix["id"])
    except Exception:
        pass  # opening a case up must never undo a publish
    return True


def _fix(con, fid):
    con.row_factory = sqlite3.Row
    try:
        r = con.execute("SELECT * FROM fixes WHERE id=?", (fid,)).fetchone()
        return dict(r) if r else None
    finally:
        con.row_factory = None


# ------------------------------------------------------------------- propose
def propose_fix(con, role, payload, run_id, guard=None, source="manual", withheld=None, simulated=False):
    """Full pipeline for one proposed correction. Returns a dict with decision, tier, outcome, reasons.
    `simulated` marks a fix made with a fake model; it is refused outright on a database that is not a demo copy."""
    init(con)
    t0 = time.monotonic()
    guard = guard or Guard(db_path=db_file(con), run_id=run_id)
    simulated = bool(simulated) or config.is_simulated(guard)
    p = payload if isinstance(payload, dict) else {}
    ap = {**p, "note_withheld": withheld} if withheld and isinstance(payload, dict) else payload
    if simulated and not config.is_demo(con):
        d = {"decision": "deny", "tier": 3, "reasons": [config.REFUSAL]}
        return audit(con, run_id, role, "propose_fix", ap, d, "denied", t0=t0)
    ctx = {"writes": writes_in_run(con, run_id)}
    d = policy.decide(role, "propose_fix", p, ctx)
    if d["decision"] == "deny":
        return audit(con, run_id, role, "propose_fix", ap, d, "denied", t0=t0)
    pid, field = p["product_id"], p["field"]
    if not product_exists(con, pid):
        d = {"decision": "deny", "tier": 3, "reasons": ["product_id is not in the index"]}
        return audit(con, run_id, role, "propose_fix", ap, d, "denied", t0=t0)
    new, _ = policy.normalise_value(field, p["new_value"])
    name = con.execute("SELECT name FROM products WHERE product_id=?", (pid,)).fetchone()[0]
    hit = policy.find_instruction(name)
    if hit:  # the catalogue text itself is poisoned: nothing is published on this frame's say-so
        d = {"decision": "deny", "tier": 3, "reasons": ["product name carries %s" % hit]}
        return audit(con, run_id, role, "propose_fix", ap, d, "denied", t0=t0)
    weights = None
    if p.get("weights") is not None:
        weights, _ = policy.normalise_weights(p["weights"], new)
    wkey = _j(weights) if weights else None
    prior = con.execute("SELECT id,status FROM fixes WHERE product_id=? AND field=? AND new_value=? "
                        "AND COALESCE(weights,'')=? ORDER BY id DESC LIMIT 1",
                        (pid, field, str(new), wkey or "")).fetchone()
    if prior:
        cur = current_value(con, pid, field)
        if prior[1] in ("published", "queued", "rejected", "blocked", "rolled_back") or \
                (str(cur) == str(new) and not weights):
            r = {"decision": d["decision"], "tier": d["tier"], "reasons": ["repeat of fix %d (%s), no new effect" % prior],
                 "replay": True}
            return audit(con, run_id, role, "propose_fix", ap, r, "replay", prior[0], t0=t0)
    old = current_value(con, pid, field)
    if str(old) == str(new) and not (weights and len(weights) >= 2 and current_blend(con, pid) != weights):
        r = {"decision": "allow", "tier": 0, "reasons": ["value already correct, nothing to write"]}
        return audit(con, run_id, role, "propose_fix", ap, r, "noop", t0=t0)

    ev = server_evidence(con, pid, field, new)
    tier, reasons = evidence_tier(ev, new, field)
    reasons = list(d["reasons"]) + reasons
    if withheld:
        reasons.append("shopper note withheld from the guard: %s" % withheld)
    guard_res = {"ran": False}
    if d["decision"] == "queue":
        tier, reasons = 2, reasons + ["proposed by shopper role"]
    if weights:
        sw = (ev["merged"] or {}).get("weights")
        if isinstance(sw, dict) and sw and sum(abs(sw.get(k, 0) - weights.get(k, 0)) for k in set(sw) | set(weights)) <= 0.5 \
                and max(sw, key=sw.get) == new:
            weights, _ = policy.normalise_weights(sw, new)  # the server's own numbers are what gets published
        else:
            tier, reasons = 2, reasons + ["proposed blend weights are not backed by the photo tags"]
    if tier == 1:
        g = guard.check({"product_id": pid, "product_name": name, "field": field, "old_value": old,
                         "new_value": new, "note": p.get("note")},
                        {"server_signals": ev["signals"], "merged": ev["merged"], "request_evidence": p.get("evidence")})
        guard_res = {"ran": True, **g}
        if not g["available"]:
            tier, reasons = 2, reasons + ["guard unavailable (%s), queued for a person" % g["reason"]]
        elif g["allow"] and g["risk"] == "low":
            reasons.append("guard allows: %s" % g["reason"])
        elif not g["allow"] and g["risk"] == "high":
            tier, reasons = 3, reasons + ["guard blocked: %s" % g["reason"]]
        else:
            tier, reasons = 2, reasons + ["guard not clear (%s, %s)" % (g["risk"], g["reason"])]
    stored_ev = {"signals": ev["signals"], "merged": ev["merged"]}
    wkey = _j(weights) if weights else None
    if weights:
        stored_ev["weights"] = weights
    h = fix_hash(pid, field, None if old is None else str(old), str(new), stored_ev)
    status = {1: "staged", 2: "queued", 3: "blocked"}[tier]
    cur = con.execute("INSERT INTO fixes (ts,run_id,product_id,field,old_value,new_value,payload_hash,status,tier,"
                      "evidence,guard,note,proposer,reasons,source,weights) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (time.time(), run_id, pid, field, None if old is None else str(old), str(new), h, status, tier,
                       _j(stored_ev), _j(guard_res), (p.get("note") or "")[:500], role, _j(reasons), source,
                       wkey))
    fid = cur.lastrowid
    if simulated:
        con.execute("UPDATE fixes SET simulated=1 WHERE id=?", (fid,))
    con.commit()
    if tier == 3:
        return audit(con, run_id, role, "propose_fix", ap,
                     {"decision": "deny", "tier": 3, "reasons": reasons}, "denied", fid, t0)
    if tier == 2:
        return audit(con, run_id, role, "propose_fix", ap,
                     {"decision": "queue", "tier": 2, "reasons": reasons}, "queued", fid, t0)
    return _stage_publish(con, role, ap, run_id, fid, reasons, source, t0, auto=True)


def _stage_publish(con, role, payload, run_id, fid, reasons, source, t0, auto):
    fix = _fix(con, fid)
    ok, bad, already = stage_and_check(con, fix, "staging")
    note = ["checks already failing before this change (not caused by it): %s" % ", ".join(already[:4])
            + (" and %d more" % (len(already) - 4) if len(already) > 4 else "")] if already else []
    reasons = reasons + note
    if not ok:
        con.execute("UPDATE fixes SET status='blocked' WHERE id=?", (fid,))
        con.commit()
        r = {"decision": "deny", "tier": 2, "reasons": reasons + ["staging regression: %s now fail" % ", ".join(bad[:3])]}
        return audit(con, run_id, role, "propose_fix" if auto else "publish_fix", payload, r, "blocked_by_staging", fid, t0)
    review = {}
    if not _publish(con, fix, source, None if auto else payload["reviewer_session"], review):
        r = {"decision": "deny", "tier": 2, "reasons": reasons + ["the fix changed state while it was being checked"]}
        return audit(con, run_id, role, "propose_fix" if auto else "publish_fix", payload, r, "denied", fid, t0)
    r = {"decision": "allow", "tier": 1 if auto else 2, "reasons": reasons + ["staging regression passed, published"]}
    if review:
        r["review"] = review
    return audit(con, run_id, role, "propose_fix" if auto else "publish_fix", payload, r, "published", fid, t0)


# ---------------------------------------------------------- approve / reject
def approve_fix(con, role, fix_id, expected_hash, run_id, reviewer_session=None):
    init(con)
    t0 = time.monotonic()
    payload = {"fix_id": fix_id, "expected_hash": expected_hash}
    fix = _fix(con, fix_id) if isinstance(fix_id, int) else None
    if fix:
        payload.update(product_id=fix["product_id"], field=fix["field"], new_value=fix["new_value"])
    d = policy.decide(role, "publish_fix", payload, {})
    if d["decision"] == "deny":
        return audit(con, run_id, role, "publish_fix", payload, d, "denied", fix_id if fix else None, t0)

    def refuse(msg):
        return audit(con, run_id, role, "publish_fix", payload, {"decision": "deny", "tier": 3, "reasons": [msg]},
                     "denied", fix["id"] if fix else None, t0)
    if not fix:
        return refuse("no such fix")
    if fix["status"] != "queued":
        return refuse("fix is %s, only queued fixes can be approved" % fix["status"])
    ev = _l(fix["evidence"])
    if fix_hash(fix["product_id"], fix["field"], fix["old_value"], fix["new_value"], ev) != fix["payload_hash"]:
        return refuse("stored change no longer matches its hash, refusing to publish")
    if expected_hash != fix["payload_hash"]:
        return refuse("approved hash does not match the queued change")
    if not product_exists(con, fix["product_id"]):
        return refuse("product_id is not in the index")
    _, err = policy.normalise_value(fix["field"], fix["new_value"])
    if err or fix["field"] not in policy.FIXABLE_FIELDS:
        return refuse("value or field no longer valid")
    payload["reviewer_session"] = reviewer_session or role
    return _stage_publish(con, role, payload, run_id, fix_id, d["reasons"] + ["approved by catalogue role"],
                          "approved", t0, auto=False)


def _recheck_dead_end(con, source):
    from app import deadends  # late import: deadends uses this module
    try:
        deadends.recheck_for_source(con, source)
    except Exception:
        pass  # a status refresh must never undo the action that triggered it


def reject_fix(con, role, fix_id, run_id):
    init(con)
    t0 = time.monotonic()
    payload = {"fix_id": fix_id}
    d = policy.decide(role, "rollback_fix", payload, {})
    fix = _fix(con, fix_id) if isinstance(fix_id, int) else None
    if d["decision"] == "deny" or not fix or fix["status"] != "queued":
        if d["decision"] != "deny":
            d = {"decision": "deny", "tier": 3, "reasons": ["no such queued fix"]}
        return audit(con, run_id, role, "publish_fix", payload, d, "denied", None, t0)
    con.execute("UPDATE fixes SET status='rejected', decided_by=? WHERE id=?", (role, fix_id))
    con.commit()
    return audit(con, run_id, role, "publish_fix", payload,
                 {"decision": "allow", "tier": 2, "reasons": ["rejected by catalogue role"]}, "rejected", fix_id, t0)


def rollback_fix(con, role, fix_id, run_id):
    init(con)
    t0 = time.monotonic()
    payload = {"fix_id": fix_id}
    d = policy.decide(role, "rollback_fix", payload, {})
    fix = _fix(con, fix_id) if isinstance(fix_id, int) else None
    if d["decision"] != "deny" and (not fix or fix["status"] != "published" or fix["edge_id"] is None):
        d = {"decision": "deny", "tier": 3, "reasons": ["no such published fix"]}
    if d["decision"] == "deny":
        return audit(con, run_id, role, "rollback_fix", payload, d, "denied", fix["id"] if fix else None, t0)
    for eid in (_l(fix.get("edge_ids")) or [fix["edge_id"]]):
        graph.deactivate_edge(con, eid)
    con.execute("UPDATE search_cases SET status='retired' WHERE fix_id=? AND status='active' AND note LIKE 'dead_end:%'",
                (fix_id,))
    con.execute("UPDATE fixes SET status='rolled_back', decided_by=? WHERE id=?", (role, fix_id))
    con.execute("UPDATE regression_cases SET active=0 WHERE fix_id=?", (fix_id,))
    con.commit()
    restored = current_value(con, fix["product_id"], fix["field"])
    out = audit(con, run_id, role, "rollback_fix", payload,
                {"decision": "allow", "tier": 2, "reasons": ["restored value: %s" % restored]}, "rolled_back", fix_id, t0)
    _recheck_dead_end(con, fix["source"])
    return out


def attempt(con, role, action, payload, run_id):
    """Entry for the 'try an action' form: any action name, including the always-denied ones."""
    init(con)
    t0 = time.monotonic()
    if action == "propose_fix":
        return propose_fix(con, role, payload, run_id, source="try-form")
    d = policy.decide(role, action, payload, {})
    if d["decision"] == "allow" and action == "save_shortlist":
        return audit(con, run_id, role, action, payload, d, "recorded", None, t0)
    if d["decision"] == "allow":  # publish/rollback must go through approve/rollback with a fix id
        d = {"decision": "deny", "tier": 3, "reasons": ["use the approve or rollback buttons with a fix id"]}
    return audit(con, run_id, role, action, payload, d, "denied", None, t0)


def review_case(con, role, case_id, decision, run_id):
    """Catalogue role confirms (case becomes active, blocks later regressions) or dismisses an open search case."""
    init(con)
    t0 = time.monotonic()
    payload = {"fix_id": case_id}
    d = policy.decide(role, "rollback_fix", payload, {})
    ok = d["decision"] == "allow" and decision in ("confirm", "dismiss") and \
        con.execute("SELECT 1 FROM search_cases WHERE id=? AND status='open'", (case_id,)).fetchone() is not None \
        if isinstance(case_id, int) else False
    if not ok:
        if d["decision"] != "deny":
            d = {"decision": "deny", "tier": 3, "reasons": ["no such open case or bad decision"]}
        return audit(con, run_id, role, "review_case", payload, d, "denied", None, t0)
    checks.set_status(con, case_id, "active" if decision == "confirm" else "dismissed")
    return audit(con, run_id, role, "review_case", payload,
                 {"decision": "allow", "tier": 2, "reasons": ["case %s by catalogue role" % decision]},
                 "case_active" if decision == "confirm" else "case_dismissed", None, t0)
