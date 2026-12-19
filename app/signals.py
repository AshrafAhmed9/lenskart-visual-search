"""Low-cost, label-free search friction signals from short-lived shopper sessions.

Only structured visual conditions, run ids, result ids and a hashed shopper id are
stored. Search text, prescriptions, feedback notes and raw shopper ids are not read.
"""
import hashlib
import json
import sqlite3
import time

SESSION_SECONDS = 300
RETENTION_SECONDS = 30 * 24 * 60 * 60
MIN_OVERLAP = 0.25
VISUAL_FIELDS = {"colour", "color", "shape", "shape_blend", "pastel", "transparency", "rim", "material"}

DDL = """
CREATE TABLE IF NOT EXISTS behavior_searches (
  run_id TEXT PRIMARY KEY, shopper_hash TEXT NOT NULL, ts REAL NOT NULL,
  traits TEXT NOT NULL, summary TEXT NOT NULL, top_ids TEXT NOT NULL,
  liked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS behavior_searches_session ON behavior_searches(shopper_hash,ts DESC);
CREATE TABLE IF NOT EXISTS behavior_signals (
  id INTEGER PRIMARY KEY, dedup_key TEXT UNIQUE NOT NULL, ts REAL NOT NULL,
  shopper_hash TEXT NOT NULL, kind TEXT NOT NULL, reason TEXT NOT NULL,
  previous_run_id TEXT, run_id TEXT NOT NULL, previous TEXT NOT NULL,
  current TEXT NOT NULL, overlap REAL NOT NULL, intent_key TEXT NOT NULL,
  top_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS behavior_signals_group ON behavior_signals(kind,intent_key,ts DESC);
CREATE INDEX IF NOT EXISTS behavior_signals_ts ON behavior_signals(ts);
"""


def _con(db_path):
    con = sqlite3.connect(db_path, timeout=0.05)
    con.row_factory = sqlite3.Row
    con.executescript(DDL)
    cols = {row[1] for row in con.execute("PRAGMA table_info(behavior_signals)")}
    if "top_ids" not in cols:
        con.execute("ALTER TABLE behavior_signals ADD COLUMN top_ids TEXT NOT NULL DEFAULT '[]'")
    return con


def _shopper_hash(shopper_id):
    if not isinstance(shopper_id, str) or not shopper_id.strip():
        return None
    # Stable pseudonymous key for the local tracker. Never persist the supplied id.
    return hashlib.sha256(("lens-search-signal-v1\0" + shopper_id).encode()).hexdigest()


def _traits(parsed):
    if not isinstance(parsed, dict):
        return []
    out = []
    for polarity in ("must", "avoid"):
        for cond in parsed.get(polarity) or []:
            if not isinstance(cond, dict):
                continue
            field = str(cond.get("field", "")).lower()
            if field not in VISUAL_FIELDS:
                continue
            field = "colour" if field == "color" else field
            values = cond.get("values") or ([cond["value"]] if "value" in cond else [])
            for value in values:
                out.append((polarity, field, str(value).strip().lower().replace(" ", "_")))
    return sorted(set(out))


def _summary(traits):
    return ", ".join(("avoid " if p == "avoid" else "") + f"{f}={v}" for p, f, v in traits) or "visual style"


def _overlap(a, b):
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left or right else 0.0


def _successful(result):
    return (isinstance(result, dict) and not result.get("clarify")
            and not result.get("suspicious_input") and not result.get("unavailable")
            and not result.get("no_match") and int(result.get("exact_count") or 0) > 0
            and bool(result.get("results")) and bool(result.get("run_id")))


def observe_search(db_path, shopper_id, result):
    """Record a successful text search and return its optional shopper-safe refinement hint."""
    shopper = _shopper_hash(shopper_id)
    if not shopper:
        return None
    if not _successful(result):
        _clear_session(db_path, shopper)
        return None
    current_traits = _traits(result.get("parsed"))
    if not current_traits:
        _clear_session(db_path, shopper)
        return None
    now = time.time()
    top_ids = [str(row.get("product_id")) for row in result["results"] if row.get("product_id")]
    if not top_ids:
        return None
    con = _con(db_path)
    try:
        con.execute("DELETE FROM behavior_searches WHERE ts<?", (now - SESSION_SECONDS,))
        con.execute("DELETE FROM behavior_signals WHERE ts<?", (now - RETENTION_SECONDS,))
        previous = con.execute("SELECT * FROM behavior_searches WHERE shopper_hash=? AND ts>=? "
                               "ORDER BY ts DESC LIMIT 1", (shopper, now - SESSION_SECONDS)).fetchone()
        hint = None
        if previous and not previous["liked"]:
            prev_traits = [tuple(x) for x in json.loads(previous["traits"])]
            old, new = set(prev_traits), set(current_traits)
            overlap = _overlap(json.loads(previous["top_ids"]), top_ids)
            if old and old < new and old & new and overlap >= MIN_OVERLAP:
                reason = f"You narrowed {_summary(prev_traits)} to {_summary(current_traits)}; similar results stayed."
                intent_key = json.dumps([prev_traits, current_traits], separators=(",", ":"))
                dedup = f"refinement:{shopper}:{previous['run_id']}:{result['run_id']}"
                con.execute("INSERT OR IGNORE INTO behavior_signals "
                            "(dedup_key,ts,shopper_hash,kind,reason,previous_run_id,run_id,previous,current,overlap,intent_key,top_ids) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (dedup, now, shopper, "refinement", reason, previous["run_id"], result["run_id"],
                             _summary(prev_traits), _summary(current_traits), overlap, intent_key, json.dumps(top_ids)))
                # Do not expose the prior run identifier to the shopper.
                hint = {"reason": reason, "overlap": round(overlap, 4)}
        con.execute("INSERT OR REPLACE INTO behavior_searches "
                    "(run_id,shopper_hash,ts,traits,summary,top_ids,liked) VALUES (?,?,?,?,?,?,0)",
                    (result["run_id"], shopper, now, json.dumps(current_traits), _summary(current_traits),
                     json.dumps(top_ids)))
        con.commit()
        return hint
    finally:
        con.close()


def _clear_session(db_path, shopper):
    con = _con(db_path)
    try:
        con.execute("DELETE FROM behavior_searches WHERE shopper_hash=?", (shopper,))
        con.commit()
    finally:
        con.close()


def observe_feedback(db_path, shopper_id, run_id, product_id, kind):
    """Count only deduplicated negative feedback for a result stored as shown to this shopper."""
    shopper = _shopper_hash(shopper_id)
    if not shopper or kind not in ("like", "reject", "wrong"):
        return
    con = _con(db_path)
    try:
        row = con.execute("SELECT * FROM behavior_searches WHERE run_id=? AND shopper_hash=?",
                          (run_id, shopper)).fetchone()
        if row and row["ts"] < time.time() - SESSION_SECONDS:
            row = None
        if not row or str(product_id) not in json.loads(row["top_ids"]):
            return
        if kind == "like":
            con.execute("UPDATE behavior_searches SET liked=1 WHERE run_id=?", (run_id,))
            con.commit()
            return
        reason = "Rejected a shown result" if kind == "reject" else "Reported a shown result as wrong"
        dedup = f"feedback:{shopper}:{run_id}:{product_id}:{kind}"
        intent_key = json.dumps(json.loads(row["traits"]), separators=(",", ":"))
        prior = con.execute("SELECT top_ids FROM behavior_signals WHERE kind=? AND intent_key=? "
                            "ORDER BY ts DESC LIMIT 1", (kind, intent_key)).fetchone()
        overlap = _overlap(json.loads(prior["top_ids"]), json.loads(row["top_ids"])) if prior else 0.0
        con.execute("INSERT OR IGNORE INTO behavior_signals "
                    "(dedup_key,ts,shopper_hash,kind,reason,previous_run_id,run_id,previous,current,overlap,intent_key,top_ids) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (dedup, time.time(), shopper, kind, reason, None, run_id,
                     row["summary"], row["summary"], overlap, intent_key, row["top_ids"]))
        con.commit()
    finally:
        con.close()


def control_items(db_path):
    """Reviewer-only aggregate. No raw shopper ids or feedback notes leave this module."""
    con = _con(db_path)
    try:
        con.execute("DELETE FROM behavior_signals WHERE ts<?", (time.time() - RETENTION_SECONDS,))
        con.commit()
        rows = con.execute("SELECT * FROM behavior_signals WHERE ts>=? ORDER BY ts DESC LIMIT 2000",
                           (time.time() - RETENTION_SECONDS,)).fetchall()
        grouped = {}
        for row in rows:
            key = (row["kind"], row["intent_key"], row["reason"], row["previous"], row["current"])
            item = grouped.setdefault(key, {"reason": row["reason"], "previous_run_id": row["previous_run_id"],
                                             "run_id": row["run_id"], "previous": row["previous"],
                                             "current": row["current"], "overlap_values": [], "shoppers": set(),
                                             "_events": 0, "_ts": row["ts"]})
            item["overlap_values"].append(float(row["overlap"]))
            item["shoppers"].add(row["shopper_hash"])
            item["_events"] += 1
        items = []
        for item in grouped.values():
            shoppers, count = len(item["shoppers"]), item["_events"]
            # A lone dislike is weak evidence; only show corroborated or repeated issues.
            if item["reason"].startswith(("Rejected", "Reported")) and shoppers < 2 and count < 2:
                continue
            item["shoppers"] = shoppers
            item["overlap"] = round(sum(item.pop("overlap_values")) / count, 4)
            repeated_issue = item["reason"].startswith(("Rejected", "Reported")) and (shoppers >= 2 or count >= 2)
            item["priority"] = ("high" if repeated_issue or shoppers >= 3 else
                                "medium" if shoppers >= 2 or count >= 2 else "low")
            item.pop("_events")
            items.append(item)
        items.sort(key=lambda x: ({"high": 0, "medium": 1, "low": 2}[x["priority"]], -x["shoppers"], -x["_ts"]))
        for item in items:
            item.pop("_ts", None)
        return {"items": items}
    finally:
        con.close()
