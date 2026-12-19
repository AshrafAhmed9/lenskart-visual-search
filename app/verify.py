"""Second, independent check of every returned frame against every must and avoid condition.

rank.py filters with array masks; this module re-checks each frame with plain per-frame code,
so a bug in either shows up as a dropped frame. It also drops ids that are not in the index.
"""
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

LOOK_TRAITS = {"colour", "transparency", "pastel", "shape", "thickness", "bridge"}
CONF_OK = 0.6
BLEND_MIN = 0.2  # keep equal to rank.BLEND_MIN
UNCONFIRMED = "not confirmed from photo"


def matches(frame, cond, conservative=False):
    f, v = cond["field"], cond["values"]
    t = frame["traits"]
    if f == "price_max":
        return frame["price"] is not None and frame["price"] <= float(v[0])
    if f == "shape_blend":
        return frame.get("shape_photo", False) and all(frame["shape_w"].get(sh, 0.0) >= BLEND_MIN for sh in v)
    if f == "price_min":
        return frame["price"] is not None and frame["price"] >= float(v[0])
    if f == "pastel":
        p = frame["pastel"]
        yes = (p is not None and p >= 0.5) or (frame.get("pastel_px") or 0.0) >= 0.5  # photo at any confidence, or pixels
        return yes if "yes" in v else (p is not None and p < 0.5 and not yes)
    if f == "colour":
        colours = frame.get("avoid_colours", frame["colours"]) if conservative else frame["colours"]
        return bool(set(colours) & set(v))
    if f == "material":
        return (t.get("material", {}).get("value") in v) or (frame["material_specific"] in v)
    if f == "gender":
        return t.get("gender", {}).get("value") in (list(v) if list(v) == ["unisex"] else list(v) + ["unisex"])
    if f in ("style", "occasion"):
        return bool(set(str(t.get(f, {}).get("value") or "").split(",")) & set(v))
    return t.get(f, {}).get("value") in v


def verify(frames, must, avoid, known_ids=None):
    """frames: list of frame dicts. -> (kept, dropped[(product_id, reason)])."""
    kept, dropped = [], []
    for fr in frames:
        pid = fr["product_id"]
        if known_ids is not None and pid not in known_ids:
            dropped.append((pid, "not in index"))
            continue
        bad = next((f"fails {c['field']}={c['values']}" for c in must if not matches(fr, c)), None) \
            or next((f"hits avoided {c['field']}={c['values']}" for c in avoid
                     if matches(fr, c, conservative=True)), None)
        if bad:
            dropped.append((pid, bad))
        else:
            kept.append(fr)
    return kept, dropped


def warnings(frame, conds):
    """Look conditions that rest on the catalogue or a low-confidence tag."""
    out = []
    for c in conds:
        f = c["field"]
        if f not in LOOK_TRAITS:
            continue
        t = frame["traits"].get(f)
        if f == "pastel" and frame["pastel"] is None:
            out.append(f"{f}: {UNCONFIRMED}")
        elif not t or t["source"] == "catalogue" or (t["confidence"] or 0) < CONF_OK:
            out.append(f"{f}: {UNCONFIRMED}")
    return list(dict.fromkeys(out))


def vision_check(frames, conds, client=None, timeout=0.8):
    """Hook for the top-3 vision check. `client.check(product_id, conds)` returns True/False.
    Inactive without a client. Frames that do not answer within the timeout are reported unverified."""
    if client is None:
        return {"status": "inactive", "results": {}, "unverified": []}
    top = frames[:3]
    ex = ThreadPoolExecutor(max_workers=max(1, len(top)))
    futs = {fr["product_id"]: ex.submit(client.check, fr["product_id"], conds) for fr in top}
    results, unverified = {}, []
    import time
    end = time.monotonic() + timeout
    for pid, fut in futs.items():
        try:
            results[pid] = bool(fut.result(timeout=max(0.0, end - time.monotonic())))
        except (FutTimeout, Exception):
            unverified.append(pid)
    ex.shutdown(wait=False, cancel_futures=True)
    return {"status": "ran", "results": results, "unverified": unverified}


# ---------------------------------------------------------------- raw evidence
EVIDENCE_FIELDS = ("colour", "transparency", "pastel", "shape")
VOTE_CONF = 0.5


def _raw_rows(con, pid, trait):
    r = con.execute("SELECT value,source,evidence FROM tags WHERE product_id=? AND trait=?", (pid, trait)).fetchone() \
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone() else None
    if not r or r[1] == "catalogue":
        return None
    try:
        return json.loads(r[2]) or {}
    except (TypeError, ValueError):
        return None


def _says(field, view, values):
    """(what the view says, does it match the condition) for one raw view answer, or None if unreadable."""
    if not isinstance(view, dict):
        return None
    if field == "shape":
        w = view.get("weights")
        v = max(w, key=w.get) if isinstance(w, dict) and w else None
        return (v, v in values) if v else None
    v = view.get("value")
    if v is None:
        return None
    if field == "pastel":
        try:
            return (float(v), (float(v) >= 0.5) == ("yes" in values))
        except (TypeError, ValueError):
            return None
    v = str(v).lower()
    v = {"transparent": "clear"}.get(v, v) if field == "colour" and "transparent" not in values else v
    return (v, v in values)


def evidence_check(con, frame, cond):
    """Re-read the raw stored answers (both photo views, then pixel measurements), not the merged tag.
    -> {"verdict": supports | contradicts | no_evidence | skipped, "evidence": [...]}.
    Contradicts only when nothing supports the condition and at least one confident reading opposes it."""
    f, values = cond["field"], [str(x).lower() for x in cond["values"]]
    t = frame["traits"].get(f)
    if f not in EVIDENCE_FIELDS or not t or t["source"] != "photo":
        return {"verdict": "skipped", "evidence": []}  # catalogue or published-correction values have no photo to re-read
    raw = _raw_rows(con, frame["product_id"], f)
    if raw is None:
        return {"verdict": "no_evidence", "evidence": []}
    used = []

    def add(name, got, ok, conf):
        used.append({"source": name, "says": got, "matches": ok, "confidence": conf})

    for name in ("front", "side"):
        view = raw.get(name)
        said = _says(f, view, values)
        if said:
            add(name, said[0], said[1], (view or {}).get("confidence") or 0)
    if f == "colour":  # a second colour on the frame also counts
        sec = _raw_rows(con, frame["product_id"], "secondary_colour") or {}
        for name in ("front", "side"):
            v = sec.get(name)
            if isinstance(v, dict) and str(v.get("value") or "").lower() in values:
                add("secondary_" + name, v["value"], True, v.get("confidence") or 0)
    pix = raw.get("pixels")
    for name in ("front", "side"):
        pm = pix.get(name) if isinstance(pix, dict) else None
        if isinstance(pm, dict) and pm.get("ok"):
            if f == "colour" and pm.get("colour_family"):
                add("pixels_" + name, pm["colour_family"], pm["colour_family"] in values, 1.0)
            elif f == "pastel" and pm.get("pastel") is not None:
                add("pixels_" + name, pm["pastel"], (pm["pastel"] >= 0.5) == ("yes" in values), 1.0)
    confident = [u for u in used if u["confidence"] >= VOTE_CONF]
    if any(u["matches"] for u in confident):
        verdict = "supports"
    elif any(not u["matches"] for u in confident):
        verdict = "contradicts"
    else:
        verdict = "no_evidence"
    return {"verdict": verdict, "evidence": used}


def evidence_filter(con, frames, must, n=3, on_verdict=None):
    """Check the first n surviving frames against each look condition in `must` and remove any frame whose raw
    evidence contradicts one. -> (kept, dropped[(product_id, reason)]). on_verdict(frame, cond, result) logs each check."""
    conds = [c for c in must if c["field"] in EVIDENCE_FIELDS]
    kept, dropped, checked = [], [], 0
    for fr in frames:
        if checked >= n or not conds:
            kept.append(fr)
            continue
        bad = None
        for c in conds:
            res = evidence_check(con, fr, c)
            if on_verdict:
                on_verdict(fr, c, res)
            if res["verdict"] == "contradicts" and not bad:
                bad = "raw photo evidence contradicts %s=%s" % (c["field"], c["values"])
        if bad:
            dropped.append((fr["product_id"], bad))
        else:
            kept.append(fr)
            checked += 1
    return kept, dropped
