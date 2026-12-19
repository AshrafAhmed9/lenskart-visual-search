"""Constraint-preserving alternatives for a single frame.

This endpoint uses the catalogue and effective graph traits only. It does not call
models or write product/trait data; the only write is a small, non-sensitive trace.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import catalog, config, graph, trace
from app.rank import FACE_RULES, all_colour_values, disputed_colour_values

router = APIRouter()
MAX_RESULTS = 3
PASTEL_THRESHOLD = 0.5
PHOTO_CONFIDENCE = 0.6


class AlternativesRequest(BaseModel):
    product_id: str = Field(min_length=1, max_length=100)
    change: Literal["cheaper", "pastel", "clearer"]
    size: str | None = None
    price_max: float | None = Field(default=None, ge=0)
    target_price: float | None = Field(default=None, ge=0)
    locks: list[Literal["colour", "material", "rim"]] = Field(default_factory=list)
    avoid_colours: list[str] = Field(default_factory=list)
    face_shape: str | None = None


def _colour_set(row: dict, traits: dict) -> set[str]:
    return all_colour_values(row, traits)


def _avoid_colour_set(row: dict, traits: dict) -> set[str]:
    """Use the search ranker's conservative set for avoided frame colours."""
    return all_colour_values(row, traits)


def _real_pastel(con: sqlite3.Connection, row: dict, traits: dict) -> tuple[bool, str | None]:
    t = traits.get("pastel", {})
    try:
        value = float(t.get("value"))
    except (TypeError, ValueError):
        value = None
    # A reviewed correction is authoritative in either direction. Never let stale
    # photo pixels undo an explicit negative correction.
    if t.get("source") == "correction":
        return (value is not None and value >= PASTEL_THRESHOLD,
                "published correction marks this frame pastel" if value is not None and value >= PASTEL_THRESHOLD else None)
    if (t.get("source") == "photo" and value is not None and value >= PASTEL_THRESHOLD
            and float(t.get("confidence") or 0) >= PHOTO_CONFIDENCE):
        return True, f"photo tag says pastel (confidence {float(t['confidence']):.2f})"
    if (t.get("source") == "photo" and value is not None and value < PASTEL_THRESHOLD
            and float(t.get("confidence") or 0) >= PHOTO_CONFIDENCE):
        return False, None
    tag = con.execute("SELECT evidence FROM tags WHERE product_id=? AND trait='pastel'", (row["product_id"],)).fetchone() \
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tags'").fetchone() else None
    try:
        evidence = json.loads(tag[0]) if tag else {}
    except (TypeError, ValueError):
        evidence = {}
    px = (evidence.get("pixels") or {}).get("front") or {}
    try:
        score = float(px.get("pastel")) if px.get("ok") else None
    except (TypeError, ValueError):
        score = None
    if score is not None and score >= PASTEL_THRESHOLD:
        return True, f"front-photo pixel check supports pastel ({score:.2f})"
    return False, None


def _real_clearer(traits: dict) -> tuple[bool, str | None]:
    t = traits.get("transparency", {})
    value = str(t.get("value") or "").lower()
    source = t.get("source")
    if value not in {"transparent", "clear"}:
        return False, None
    if source == "correction":
        return True, "published correction says transparent"
    if source == "photo" and float(t.get("confidence") or 0) >= PHOTO_CONFIDENCE:
        return True, f"photo tag says transparent (confidence {float(t['confidence']):.2f})"
    return False, None


def _payload(row: dict, traits: dict) -> dict:
    photo = f"/photo/{row['product_id']}/front" if row.get("front_path") and Path(row["front_path"]).is_file() else None
    colour = traits.get("colour", {}).get("value")
    if graph.norm_catalogue("colour", colour) in disputed_colour_values(row, traits):
        colour = None
    return {"product_id": row["product_id"], "name": row.get("name"), "photo": photo,
            "price": row.get("price"), "shape": traits.get("shape", {}).get("value"),
            "colour": colour,
            "material": traits.get("material", {}).get("value"),
            "rim": traits.get("rim", {}).get("value"),
            "size_band": traits.get("size", {}).get("value")}


def _lock_value(field: str, traits: dict, row: dict | None = None) -> str | None:
    value = traits.get(field, {}).get("value")
    if value is None or not str(value).strip():
        return None
    value = str(value).strip().lower()
    if field == "colour":
        if row and graph.norm_catalogue("colour", value) in disputed_colour_values(row, traits):
            return None
        value = graph.norm_catalogue("colour", value)
    elif field == "rim":
        value = graph.norm_catalogue("rim", value)
    else:
        value = " ".join(value.split())
    return value


def _kept(anchor_traits: dict, candidate_traits: dict, required_size: str | None) -> list[str]:
    values = ["shape", "kind"] + (["size"] if required_size else []) + [
        "colour", "rim", "material", "thickness", "transparency", "bridge"]
    return [f"{field}={anchor_traits[field]['value']}" for field in values
            if anchor_traits.get(field, {}).get("value") is not None
            and anchor_traits.get(field, {}).get("value") == candidate_traits.get(field, {}).get("value")]


def _hidden_item(con: sqlite3.Connection, pid: str, traits: dict) -> bool:
    item = traits.get("item_type", {})
    if item.get("source") != "photo" or (item.get("confidence") or 0) < 0.9:
        return False
    if item.get("value") not in {"lens_case", "accessory", "other"}:
        return False
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='item_unhidden'").fetchone():
        if con.execute("SELECT 1 FROM item_unhidden WHERE product_id=?", (pid,)).fetchone():
            return False
    return True


def _changed(anchor_row: dict, anchor_traits: dict, row: dict, traits: dict) -> list[str]:
    changed = []
    for field in ("colour", "rim", "material", "thickness", "transparency", "bridge", "pastel"):
        before = anchor_traits.get(field, {}).get("value")
        after = traits.get(field, {}).get("value")
        if before != after and after is not None:
            changed.append(f"{field}={after}")
    before_price, after_price = anchor_row.get("price"), row.get("price")
    if before_price != after_price:
        changed.append(f"price=₹{float(after_price):g} (anchor ₹{float(before_price):g})")
    return changed


def select_alternatives(req: AlternativesRequest, con: sqlite3.Connection, rows: list[dict],
                        all_traits: dict[str, dict]) -> dict:
    t0 = time.perf_counter()
    by_id = {r["product_id"]: r for r in rows}
    anchor_row = by_id.get(req.product_id)
    if anchor_row is None:
        raise HTTPException(404, "Frame not found")
    try:
        anchor_traits = all_traits.get(req.product_id, {})
        anchor_shape = anchor_traits.get("shape", {}).get("value")
        anchor_kind = anchor_traits.get("kind", {}).get("value")
        required_size = req.size or anchor_traits.get("size", {}).get("value")
        if required_size and required_size not in {"small", "medium", "large"}:
            raise HTTPException(422, "Size must be small, medium, or large")
        anchor_price = anchor_row.get("price")
        if not anchor_shape or not anchor_kind:
            raise HTTPException(422, "The selected frame needs a known shape and kind before alternatives can preserve them")
        if anchor_price is None or not math.isfinite(float(anchor_price)):
            raise HTTPException(422, "The selected frame has no verified catalogue price")

        if _hidden_item(con, req.product_id, anchor_traits):
            raise HTTPException(422, "The selected item is not verified as eyewear")
        anchor = _payload(anchor_row, anchor_traits)
        if req.change == "clearer":
            already_clear, _ = _real_clearer(anchor_traits)
            if already_clear:
                reason = "The selected frame is already verified as transparent; no clearer change is available."
                run_id = trace.new_run_id()
                trace.step(con, run_id, "alternatives", {"anchor": req.product_id, "change": req.change},
                           {"candidate_count": 0, "returned": 0, "reason": "anchor_already_transparent"},
                           (time.perf_counter() - t0) * 1000, 0, "no_change")
                return {"anchor": anchor, "change": req.change, "kept": [], "results": [],
                        "reason": reason, "run_id": run_id}
        face_shape = (req.face_shape or "").strip().lower()
        if face_shape and face_shape not in FACE_RULES:
            raise HTTPException(422, "Face shape must be round, square, oval, heart, or oblong")
        face_fit = FACE_RULES.get(face_shape, {}).get(anchor_shape, 0)
        anchor_colors = _colour_set(anchor_row, anchor_traits)
        avoided = {graph.norm_catalogue("colour", c.strip().lower()) for c in req.avoid_colours if c.strip()}
        locks = list(dict.fromkeys(req.locks))
        anchor_lock_values = {field: _lock_value(field, anchor_traits, anchor_row) for field in locks}
        kept_names = ["shape", "kind"] + (["size"] if required_size else [])
        kept_constraints = [f"shape={anchor_shape}", f"kind={anchor_kind}"]
        if required_size:
            kept_constraints.append(f"size={required_size}")
        if face_fit >= 0.2:
            kept_names.append("face_shape")
            kept_constraints.append(f"face_shape={face_shape}")
        if req.price_max is not None:
            kept_names.append("price_max")
            kept_constraints.append(f"price_max=₹{float(req.price_max):g}")
        if req.target_price is not None:
            kept_names.append("target_price")
            kept_constraints.append(f"target_price=₹{float(req.target_price):g}")
        for field in locks:
            kept_constraints.append(f"{field}={anchor_lock_values[field] or 'unknown'}")
        if avoided:
            kept_names.append("avoid_colours")
            kept_constraints.append("avoid_colours=" + ",".join(sorted(avoided)))
        eligible_options = []
        blockers = {"photo": 0, "shape": 0, "kind": 0, "size": 0, "budget": 0,
                    "avoid": 0, "cheaper": 0, "verified_trait": 0}
        for row in rows:
            pid = row["product_id"]
            if pid == req.product_id:
                continue
            traits = all_traits.get(pid, {})
            # We only recommend an item shoppers can inspect and whose catalogue price is known.
            if not row.get("front_path") or not Path(row["front_path"]).is_file() or row.get("price") is None:
                blockers["photo"] += 1
                continue
            if _hidden_item(con, pid, traits):
                blockers["kind"] += 1
                continue
            if traits.get("shape", {}).get("value") != anchor_shape:
                blockers["shape"] += 1
                continue
            if traits.get("kind", {}).get("value") != anchor_kind:
                blockers["kind"] += 1
                continue
            if required_size and traits.get("size", {}).get("value") != required_size:
                blockers["size"] += 1
                continue
            price = float(row["price"])
            if req.price_max is not None and price > req.price_max:
                blockers["budget"] += 1
                continue
            colors = _colour_set(row, traits)
            avoid_colors = _avoid_colour_set(row, traits)
            if avoid_colors & avoided:
                blockers["avoid"] += 1
                continue
            target_evidence = None
            if req.change == "cheaper":
                if price >= float(anchor_price):
                    blockers["cheaper"] += 1
                    continue
                target_evidence = f"catalogue price ₹{price:g} is below anchor ₹{float(anchor_price):g}"
            elif req.change == "pastel":
                yes, target_evidence = _real_pastel(con, row, traits)
                if not yes:
                    blockers["verified_trait"] += 1
                    continue
                # Preserve the anchor hue whenever the effective colour is known.
                if anchor_colors and not colors.intersection(anchor_colors):
                    blockers["verified_trait"] += 1
                    continue
            else:
                yes, target_evidence = _real_clearer(traits)
                if not yes:
                    blockers["verified_trait"] += 1
                    continue
            candidate_lock_values = {field: _lock_value(field, traits, row) for field in locks}
            lock_matches = {field: anchor_lock_values[field] is not None
                            and candidate_lock_values[field] is not None
                            and candidate_lock_values[field] == anchor_lock_values[field]
                            for field in locks}
            kept = _kept(anchor_traits, traits, required_size)
            changed = _changed(anchor_row, anchor_traits, row, traits)
            evidence = [target_evidence]
            if required_size:
                evidence.append(f"same {required_size} size band")
            if face_fit >= 0.2:
                evidence.append(f"same shape keeps the selected {face_shape}-face style guidance")
            eligible_options.append({**_payload(row, traits), "saving": round(float(anchor_price) - price, 2),
                                     "kept": kept, "changed": changed, "evidence": evidence,
                                     "_shared": len(kept), "_pastel": float(traits.get("pastel", {}).get("value") or 0),
                                     "_lock_matches": lock_matches,
                                     "_target_match": req.target_price is None or price <= req.target_price})

        def sort_options(options):
            if req.change == "cheaper":
                options.sort(key=lambda x: (-x["_shared"], -x["saving"], x["product_id"]))
            elif req.change == "pastel":
                options.sort(key=lambda x: (-x["_shared"], -x["_pastel"], x["price"], x["product_id"]))
            else:
                options.sort(key=lambda x: (-x["_shared"], x["price"], x["product_id"]))
            return options

        options = sort_options([x for x in eligible_options
                                if x["_target_match"] and all(x["_lock_matches"].values())])
        results = [{k: v for k, v in option.items() if not k.startswith("_")} for option in options[:MAX_RESULTS]]
        tradeoffs = []
        if not results:
            # Each item makes exactly one requested lock concession and keeps every other hard filter.
            for field in locks:
                one_lock_relaxed = [x for x in eligible_options if x["_target_match"]
                                    and all(x["_lock_matches"].get(other, False)
                                            for other in locks if other != field)
                                    and not x["_lock_matches"].get(field, False)
                                    and _lock_value(field, all_traits[x["product_id"]], by_id[x["product_id"]]) is not None]
                if one_lock_relaxed:
                    item = {k: v for k, v in sort_options(one_lock_relaxed)[0].items() if not k.startswith("_")}
                    item.update(relax=field, explanation=(f"Keeps the other locks; relax only the {field} lock. "
                                                          f"Your selected {field} value is {anchor_lock_values[field] or 'unknown'}; "
                                                          f"this frame has {item.get(field) or 'no verified value'}."))
                    tradeoffs.append(item)
            # If every lock can be kept, expose only the smallest price increase beyond the shopper's goal.
            if req.target_price is not None:
                over_target = [x for x in eligible_options if all(x["_lock_matches"].values())
                               and float(x["price"]) > req.target_price]
                if over_target:
                    chosen = min(over_target, key=lambda x: (float(x["price"]) - req.target_price,
                                                              -x["_shared"], x["product_id"]))
                    item = {k: v for k, v in chosen.items() if not k.startswith("_")}
                    item.update(relax="target_price", explanation=(f"Keeps every lock; the closest option is "
                                                                    f"₹{float(item['price']) - req.target_price:g} over "
                                                                    f"your ₹{req.target_price:g} target."))
                    tradeoffs.append(item)
            # A cheaper search may offer the selected frame as a distinct keep-it option.
            if req.change == "cheaper":
                anchor_ok = (req.price_max is None or float(anchor_price) <= req.price_max)
                anchor_ok = anchor_ok and not (_avoid_colour_set(anchor_row, anchor_traits) & avoided)
                anchor_size = anchor_traits.get("size", {}).get("value")
                anchor_ok = anchor_ok and (not required_size or anchor_size == required_size)
                anchor_ok = anchor_ok and bool(anchor_row.get("front_path") and Path(anchor_row["front_path"]).is_file())
                anchor_ok = anchor_ok and not _hidden_item(con, req.product_id, anchor_traits)
                anchor_ok = anchor_ok and all(anchor_lock_values[field] is not None for field in locks)
                if anchor_ok:
                    fallback = {**anchor, "saving": 0.0,
                                "kept": [f"{field}={anchor_lock_values[field]}" for field in locks],
                                "changed": [], "evidence": [f"current catalogue price ₹{float(anchor_price):g}"]}
                    target_note = (f" It is ₹{float(anchor_price) - req.target_price:g} above your target."
                                   if req.target_price is not None and anchor_price > req.target_price else "")
                    fallback.update(relax="cheaper", explanation=(f"Keep your current frame at ₹{float(anchor_price):g}; "
                                                                   f"no cheaper option met all requested locks.{target_note}"))
                    tradeoffs.append(fallback)

        results = [{k: v for k, v in option.items() if not k.startswith("_")} for option in options[:MAX_RESULTS]]
        run_id = trace.new_run_id()
        if results:
            reason = f"Showing up to {len(results)} frames that preserve {', '.join(kept_names)} and meet the {req.change} evidence check."
        else:
            reason = (f"No exact {req.change} match met every lock and price goal while keeping {', '.join(kept_names)}. "
                      f"{len(tradeoffs)} clearly labeled tradeoff option(s) are available." if tradeoffs else
                      "No exact match or single-change tradeoff met your filters. No constraints were relaxed.")
        trace.step(con, run_id, "alternatives", {"anchor": req.product_id, "change": req.change,
                                                   "size": required_size, "price_max": req.price_max,
                                                   "target_price": req.target_price, "locks": locks,
                                                   "face_shape": face_shape or None,
                                                   "avoid_colours": sorted(avoided)},
                   {"exact_candidates": len(options), "exact_returned": len(results),
                    "tradeoff_counts": {key: sum(x.get("relax") == key for x in tradeoffs)
                                        for key in [*locks, "target_price", "cheaper"]},
                    "blockers": blockers,
                    "kept": kept_constraints}, (time.perf_counter() - t0) * 1000, 0,
                   "ok" if results else "no_exact_match")
        return {"anchor": anchor, "change": req.change, "kept": kept_constraints, "results": results,
                "tradeoffs": tradeoffs, "reason": reason, "run_id": run_id}
    finally:
        pass


@router.post("/api/alternatives")
def alternatives(req: AlternativesRequest):
    con = catalog.connect(config.db_path())
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
        rows = [dict(zip(cols, tuple(r))) for r in con.execute("SELECT * FROM products ORDER BY product_id")]
        all_traits = graph.all_effective_traits(con)
        return select_alternatives(req, con, rows, all_traits)
    finally:
        con.close()
