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
from app.rank import FACE_RULES

router = APIRouter()
MAX_RESULTS = 3
PASTEL_THRESHOLD = 0.5
PHOTO_CONFIDENCE = 0.6


class AlternativesRequest(BaseModel):
    product_id: str = Field(min_length=1, max_length=100)
    change: Literal["cheaper", "pastel", "clearer"]
    size: str | None = None
    price_max: float | None = Field(default=None, ge=0)
    avoid_colours: list[str] = Field(default_factory=list)
    face_shape: str | None = None


def _colour_set(row: dict, traits: dict) -> set[str]:
    values = set()
    try:
        values.update(graph.norm_catalogue("colour", x) for x in json.loads(row.get("colors") or "[]"))
    except (TypeError, ValueError):
        pass
    c = traits.get("colour", {}).get("value")
    if c:
        values.add(graph.norm_catalogue("colour", c))
    return values - {None, "other"}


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
    return {"product_id": row["product_id"], "name": row.get("name"), "photo": photo,
            "price": row.get("price"), "shape": traits.get("shape", {}).get("value"),
            "colour": traits.get("colour", {}).get("value"),
            "size_band": traits.get("size", {}).get("value")}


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


@router.post("/api/alternatives")
def alternatives(req: AlternativesRequest):
    t0 = time.perf_counter()
    con = catalog.connect(config.db_path())
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
        raw = con.execute("SELECT * FROM products WHERE product_id=?", (req.product_id,)).fetchone()
        if raw is None:
            raise HTTPException(404, "Frame not found")
        rows = [dict(zip(cols, tuple(r))) for r in con.execute("SELECT * FROM products ORDER BY product_id")]
        by_id = {r["product_id"]: r for r in rows}
        all_traits = graph.all_effective_traits(con)
        anchor_row = dict(zip(cols, tuple(raw)))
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
        if avoided:
            kept_names.append("avoid_colours")
            kept_constraints.append("avoid_colours=" + ",".join(sorted(avoided)))
        options = []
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
            if colors & avoided:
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
            kept = _kept(anchor_traits, traits, required_size)
            changed = _changed(anchor_row, anchor_traits, row, traits)
            evidence = [target_evidence]
            if required_size:
                evidence.append(f"same {required_size} size band")
            if face_fit >= 0.2:
                evidence.append(f"same shape keeps the selected {face_shape}-face style guidance")
            if colors & avoided:
                continue
            options.append({**_payload(row, traits), "saving": round(float(anchor_price) - price, 2),
                            "kept": kept, "changed": changed, "evidence": evidence,
                            "_shared": len(kept), "_pastel": float(traits.get("pastel", {}).get("value") or 0)})

        if req.change == "cheaper":
            options.sort(key=lambda x: (-x["_shared"], -x["saving"], x["product_id"]))
        elif req.change == "pastel":
            options.sort(key=lambda x: (-x["_shared"], -x["_pastel"], x["price"], x["product_id"]))
        else:
            options.sort(key=lambda x: (-x["_shared"], x["price"], x["product_id"]))
        results = [{k: v for k, v in option.items() if not k.startswith("_")} for option in options[:MAX_RESULTS]]
        run_id = trace.new_run_id()
        if results:
            reason = f"Showing up to {len(results)} frames that preserve {', '.join(kept_names)} and meet the {req.change} evidence check."
        else:
            if blockers["verified_trait"]:
                reason = (f"No verified {req.change} alternative keeps {', '.join(kept_names)} and the other filters. "
                          "No constraints were relaxed.")
            elif blockers["cheaper"] and req.change == "cheaper":
                reason = f"No strictly cheaper frame keeps {', '.join(kept_names)} and the other filters. No constraints were relaxed."
            else:
                reason = f"No available frame keeps {', '.join(kept_names)} and the other filters. No constraints were relaxed."
        trace.step(con, run_id, "alternatives", {"anchor": req.product_id, "change": req.change,
                                                   "size": required_size, "price_max": req.price_max,
                                                   "face_shape": face_shape or None,
                                                   "avoid_colours": sorted(avoided)},
                   {"candidate_count": len(options), "returned": len(results), "blockers": blockers,
                    "kept": kept_constraints}, (time.perf_counter() - t0) * 1000, 0,
                   "ok" if results else "no_match")
        return {"anchor": anchor, "change": req.change, "kept": kept_constraints, "results": results,
                "reason": reason, "run_id": run_id}
    finally:
        con.close()
