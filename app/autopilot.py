"""Control room back end: the event log and the autopilot that repairs dead ends while people watch.

Every repair step, and every search step and model call, is copied into `control_events`
(ts, run_id, kind, payload JSON). Payloads are built here from a fixed list of keys, so notes,
prescriptions and evidence text never reach the control screen.

The autopilot (CONTROL_AUTOPILOT=1) runs one repair at a time, at most MAX_REPAIRS per session, only on a
database marked as a demo copy, and stops when the runtime model budget is used up.
"""
import json
import sqlite3
import threading
import time

from app import config, deadends, trace
from app import llm as llm_mod

MAX_REPAIRS = 20
MIN_BUDGET_USD = 0.005
SESSION_START = time.time()

DDL = """
CREATE TABLE IF NOT EXISTS control_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, run_id TEXT, kind TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS control_cursor (name TEXT PRIMARY KEY, last_id INTEGER);
"""

STATE = {"status": "off", "message": "autopilot is off", "repairs": 0, "max_repairs": MAX_REPAIRS}
_mirror_lock = threading.Lock()


def connect(db):
    con = sqlite3.connect(db, timeout=30)
    con.executescript(DDL)
    return con


def set_state(status, message, con=None, **extra):
    changed = STATE["status"] != status or STATE["message"] != message
    STATE.update(status=status, message=message, **extra)
    if changed and con is not None:
        record(con, None, "status", {"status": status, "message": message})


def record(con, run_id, kind, payload):
    con.execute("INSERT INTO control_events (ts,run_id,kind,payload) VALUES (?,?,?,?)",
                (time.time(), run_id, kind, json.dumps(payload, default=str, ensure_ascii=False)))
    con.commit()


# ------------------------------------------------------------ search steps and model calls
def _conds(cs):
    out = []
    for c in cs or []:
        if isinstance(c, dict) and c.get("field"):
            out.append({"field": str(c["field"]), "values": [str(v) for v in (c.get("values") or [])][:4]})
    return out[:12]


def summarize_step(name, inputs, output, verdict):
    """A fixed-key summary of one search trace step, or None for steps the screen does not show."""
    inputs = inputs if isinstance(inputs, dict) else {}
    output = output if isinstance(output, dict) else {}
    if name == "parse":
        return {"text": str(inputs.get("text", ""))[:300], "must": _conds(output.get("must")),
                "prefer": _conds(output.get("prefer")), "avoid": _conds(output.get("avoid"))}
    if name == "filter_rank":
        return {"candidates": output.get("candidates")}
    if name == "relax":
        r = output.get("relaxed") if isinstance(output.get("relaxed"), dict) else None
        return {"relaxed": r["field"] if r and "field" in r else None}
    if name == "verify":
        d = output.get("dropped")
        return {"kept": output.get("kept"), "dropped": len(d) if isinstance(d, list) else 0}
    if name == "clarify":
        return {"clarify": True}
    if name == "verify_evidence":
        c = inputs.get("condition") if isinstance(inputs.get("condition"), dict) else {}
        ev = [{"source": str(e.get("source", ""))[:20], "says": str(e.get("says", ""))[:30],
               "matches": bool(e.get("matches")), "conf": e.get("confidence")}
              for e in (output.get("evidence") or []) if isinstance(e, dict)][:4]
        return {"frame": str(inputs.get("frame", ""))[:60], "field": str(c.get("field", "")),
                "values": [str(v) for v in (c.get("values") or [])][:3], "verdict": output.get("verdict"),
                "evidence": ev}
    if name == "request_total":
        return {}
    return None


def _cursor(con, name, first):
    r = con.execute("SELECT last_id FROM control_cursor WHERE name=?", (name,)).fetchone()
    return r[0] if r else first()


def mirror(db, since=None):
    """Copy new trace_steps and traces rows into control_events. Safe to call from several threads."""
    since = SESSION_START if since is None else since
    with _mirror_lock:
        con = connect(db)
        try:
            n = 0
            for name, table, cols in (
                    ("trace_steps", "trace_steps", "id,run_id,name,inputs,output,latency_ms,cost_usd,verdict,ts"),
                    ("traces", "traces", "id,run_id,step,ref,model,cost_usd,latency_ms,status,ts")):
                if not con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                    continue
                last = _cursor(con, name, lambda: con.execute(
                    "SELECT COALESCE(MAX(id),0) FROM %s WHERE ts < ?" % table, (since,)).fetchone()[0])
                rows = con.execute("SELECT %s FROM %s WHERE id>? ORDER BY id LIMIT 500" % (cols, table),
                                   (last,)).fetchall()
                for r in rows:
                    if name == "trace_steps":
                        _, run_id, step, inp, out, ms, cost, verdict, ts = r
                        s = summarize_step(step, _load(inp), _load(out), verdict)
                        if s is not None:
                            s.update(step=step, ms=round(ms or 0, 1), cost=round(cost or 0, 6), verdict=verdict)
                            _put(con, ts, run_id, "search_step", s)
                            n += 1
                    else:
                        _, run_id, step, ref, model, cost, ms, status, ts = r
                        _put(con, ts, run_id, "model_call", {"step": step, "ref": str(ref or "")[:80],
                                                             "model": model, "cost": round(cost or 0, 6),
                                                             "ms": ms, "status": status})
                        n += 1
                if rows:
                    con.execute("INSERT OR REPLACE INTO control_cursor (name,last_id) VALUES (?,?)",
                                (name, rows[-1][0]))
                    con.commit()
            return n
        finally:
            con.close()


def _put(con, ts, run_id, kind, payload):
    con.execute("INSERT INTO control_events (ts,run_id,kind,payload) VALUES (?,?,?,?)",
                (ts, run_id, kind, json.dumps(payload, default=str, ensure_ascii=False)))


def _load(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------ the autopilot
class Autopilot:
    """Watches dead_ends. llm_factory(db, run_id) and guard_factory(db, run_id) default to the real tagger
    and guard; tests pass fakes (a fake still needs a demo copy)."""

    def __init__(self, db, llm_factory=None, guard_factory=None, max_repairs=MAX_REPAIRS, poll=1.0):
        self.db = db
        self.llm_factory = llm_factory or (lambda d, r: deadends.make_llm(d, r, live=True))
        self.guard_factory = guard_factory or (lambda d, r: deadends.make_guard(d, r, live=True))
        self.max_repairs = max_repairs
        self.poll = poll
        self.since = SESSION_START  # a dead end counts when it opened or was hit again during this session
        self.seen = set()
        self.done = 0
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.loop, name="control-autopilot", daemon=True)
        self.thread.start()
        return self

    def loop(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001  the screen must keep running
                set_state("error", "autopilot error: %s" % type(e).__name__)
            self.stop.wait(self.poll)

    def _budget_left(self):
        try:
            b = llm_mod.budget(self.db, llm_mod.BEDROCK_CAP_USD if llm_mod.provider() == "bedrock" else None)
            return b["runtime_left"]
        except sqlite3.Error:
            return 0.0

    def tick(self):
        """One look at the database. -> the dead-end id it repaired, or None."""
        con = connect(self.db)
        try:
            if not config.is_demo(con):
                set_state("refused", "not a demo copy: the live catalogue is never auto-repaired", con)
                return None
            mirror(self.db)
            if self.done >= self.max_repairs:
                set_state("limit", "session limit of %d repairs reached" % self.max_repairs, con, repairs=self.done)
                return None
            deadends.init(con)
            all_rows = list(con.execute("SELECT id,query,reason,run_id,status,updated,attempts FROM dead_ends "
                                        "WHERE status IN ('open','still_open','fixed','unmet_demand') ORDER BY id"))
            seen_requests, todo = {}, []
            for row in all_rows:
                de_id, query, reason, search_run, status, updated, attempts = row
                de = deadends._de(con, de_id)
                key = deadends._request_key(de)
                if key in seen_requests:
                    if status in ('open', 'still_open') and updated >= self.since:
                        con.execute("UPDATE dead_ends SET status='duplicate', note=?, updated=? WHERE id=?",
                                    ("same request as dead end #%d" % seen_requests[key], time.time(), de_id))
                        con.commit()
                    continue
                seen_requests[key] = de_id
                if status in ('open', 'still_open') and updated >= self.since and de_id not in self.seen:
                    if (attempts or 0) >= 1 + deadends.MAX_RETRIES:
                        con.execute("UPDATE dead_ends SET status='retries_exhausted', note=?, updated=? WHERE id=?",
                                    ("gave up after %d tries; needs a person" % (1 + deadends.MAX_RETRIES),
                                     time.time(), de_id))
                        con.commit()
                        continue
                    todo.append((de_id, query, reason, search_run))
            if not todo:
                if STATE["status"] != "budget":
                    set_state("watching", "watching for dead ends", con, repairs=self.done)
                return None
            if self._budget_left() < MIN_BUDGET_USD:
                set_state("budget", "budget reached: no more model calls this session", con, repairs=self.done)
                return None
            if llm_mod.repair_spent_today(con) >= llm_mod.REPAIR_DAILY_BUDGET_USD:
                set_state("budget", "daily repair budget reached: no more repair calls today", con, repairs=self.done)
                return None
            de_id, query, reason, search_run = todo[0]
            con.execute("UPDATE dead_ends SET attempts=COALESCE(attempts,0)+1 WHERE id=?", (de_id,))
            con.commit()
            return self.repair_one(con, de_id, query, reason, search_run)
        finally:
            con.close()

    def repair_one(self, con, de_id, query, reason, search_run):
        run_id = "dead-end-%d-%s" % (de_id, trace.new_run_id())
        try:
            llm = self.llm_factory(self.db, run_id)
            guard = self.guard_factory(self.db, run_id)
            if hasattr(llm, "repair_budget"):
                llm.repair_budget = llm_mod.REPAIR_DAILY_BUDGET_USD
            if hasattr(guard, "repair_budget"):
                guard.repair_budget = llm_mod.REPAIR_DAILY_BUDGET_USD
        except llm_mod.MissingKeyError as e:  # includes ModelUnavailable
            set_state("model_unavailable", "model unavailable: log in to AWS and the repair will start", con)
            record(con, run_id, "model_unavailable", {"why": str(e)[:200], "de_id": de_id})
            return None
        self.seen.add(de_id)
        set_state("repairing", "repairing: %s" % query[:80], con, repairs=self.done)
        record(con, run_id, "dead_end", {"de_id": de_id, "query": query[:300], "reason": (reason or "")[:300],
                                         "search_run": search_run})
        clock = {"t": time.monotonic(), "cost": 0.0}

        def emit(step, info):
            now = time.monotonic()
            cost_now = deadends._cost(con, run_id)
            payload = _agent_payload(step, info)
            payload.update(de_id=de_id, ms=round((now - clock["t"]) * 1000), cost=round(max(0.0, cost_now - clock["cost"]), 6))
            clock["t"], clock["cost"] = now, cost_now
            record(con, run_id, step, payload)

        try:
            res = deadends.repair(con, de_id, guard, llm, run_id=run_id, emit=emit)
        except Exception as e:  # noqa: BLE001
            record(con, run_id, "error", {"de_id": de_id, "why": type(e).__name__})
            set_state("error", "repair failed: %s" % type(e).__name__, con)
            return de_id
        if res.get("status") == "model_unavailable":
            self.seen.discard(de_id)
            set_state("model_unavailable", "model unavailable: log in to AWS and the repair will start", con)
            return de_id
        self.done += 1
        after = res.get("after") or {}
        rp = after.get("replay") or {}
        record(con, run_id, "replay", {"de_id": de_id, "query": query[:300], "status": res.get("status"),
                                       "before": (res.get("before") or {}).get("count"),
                                       "after": after.get("count"), "results": rp.get("results"),
                                       "ids": (rp.get("ids") or [])[:5],
                                       "cost": (res.get("report") or {}).get("cost_usd"),
                                       "seconds": (res.get("report") or {}).get("seconds")})
        set_state("watching", "watching for dead ends", con, repairs=self.done)
        return de_id


def _agent_payload(step, info):
    """Fixed keys only. `info` comes from deadends.repair and can carry reasons that quote shopper text."""
    info = info if isinstance(info, dict) else {}
    if step == "propose":
        keys = ("product_id", "field", "value", "outcome", "tier", "fix_id")
    elif step == "candidates":
        return {"fresh": info.get("fresh"), "this_pass": info.get("this_pass"),
                "frames": [str(x) for x in (info.get("frames") or [])][:20]}
    elif step == "tag":
        return {"statuses": info.get("statuses"), "model": str(info.get("model", ""))[:60]}
    elif step == "verdict":
        keys = ("status", "simulated", "cost_usd", "seconds")
        d = {k: info.get(k) for k in keys}
        d["why"] = str(info.get("why", ""))[:200]
        return d
    elif step in ("search_before", "rerun"):
        return {"query": str(info.get("query", ""))[:300], "frames": info.get("frames_meeting_every_condition")}
    else:
        keys = ("status",)
    return {k: info.get(k) for k in keys if k in info}


_pilot = None


def start_if_enabled(db):
    """Called once from the control router. CONTROL_AUTOPILOT=1 starts the thread; anything else leaves it off."""
    global _pilot
    import os
    if os.environ.get("CONTROL_AUTOPILOT") != "1" or _pilot is not None:
        return _pilot
    _pilot = Autopilot(db).start()
    return _pilot
