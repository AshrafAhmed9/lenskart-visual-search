"""Second, independent check of every returned frame against every must and avoid condition.

rank.py filters with array masks; this module re-checks each frame with plain per-frame code,
so a bug in either shows up as a dropped frame. It also drops ids that are not in the index.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

LOOK_TRAITS = {"colour", "transparency", "pastel", "shape", "thickness", "bridge"}
CONF_OK = 0.6
BLEND_MIN = 0.2  # keep equal to rank.BLEND_MIN
UNCONFIRMED = "not confirmed from photo"


def matches(frame, cond):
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
        return p is not None and ((p >= 0.5) if "yes" in v else (p < 0.5))
    if f == "colour":
        return bool(set(frame["colours"]) & set(v))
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
            or next((f"hits avoided {c['field']}={c['values']}" for c in avoid if matches(fr, c)), None)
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
