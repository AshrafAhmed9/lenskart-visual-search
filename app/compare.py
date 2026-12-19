"""Reviewer-only, side-by-side search comparison for the local catalogue."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import catalog
from app.control_views import _reviewer_dependency
from eval.baselines import FilterSearch, KeywordSearch

router = APIRouter(dependencies=[Depends(_reviewer_dependency)])


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)


def _card(product: dict, exact: bool | None = None, close_match: bool | None = None) -> dict:
    path = product.get("front_path")
    photo = (f"/photo/{product['product_id']}/front" if path and Path(path).is_file()
             else product.get("image_url"))
    result = {"product_id": product["product_id"], "name": product.get("name"),
              "price": product.get("price"), "photo": photo}
    if exact is not None:
        result["exact"] = exact
        result["close_match"] = bool(close_match)
    return result


def _run_baseline(system, text: str, by_id: dict[str, dict]) -> dict:
    t0 = time.perf_counter()
    result = system.search(text)
    elapsed = (time.perf_counter() - t0) * 1000
    ids = [] if result.no_match else result.ids[:5]
    return {"duration_ms": round(elapsed, 2),
            "results": [_card(by_id[pid]) for pid in ids if pid in by_id],
            "no_match": not bool(ids), "message": "No results for this request." if not ids else None}


def _trace_only_engine(base_engine):
    """Clone the current local engine snapshot and disable its extra dead-end journal.

    Comparison requests still write the ordinary search trace, which the reviewer can
    inspect. They do not add a second copy of the query to the repair queue.
    """
    from app.search import Engine

    clone = object.__new__(Engine)
    clone.db_path = base_engine.db_path
    clone.llm = None
    clone.vision = None
    clone.borrowed = None
    clone.lock = base_engine.lock
    clone.index = base_engine.index
    clone._note_dead_end = lambda *args, **kwargs: None
    return clone


@router.post("/control/api/compare")
def compare_search(req: CompareRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(422, "Enter a search request")

    # The engine path is the same path served by the shopper app. Baselines load the
    # same product rows; no hand labels, votes, model client or uploaded photo is read.
    from app import main

    db_path = main.DB
    products = catalog.load_products(db_path)
    by_id = {p["product_id"]: p for p in products}
    filter_system = FilterSearch(products)
    keyword_system = KeywordSearch(products)
    filter_result = _run_baseline(filter_system, text, by_id)
    keyword_result = _run_baseline(keyword_system, text, by_id)

    base_engine = main.engine()
    engine = _trace_only_engine(base_engine)
    t0 = time.perf_counter()
    ours = engine.search(text, k=5, trace_on=True)
    elapsed = (time.perf_counter() - t0) * 1000
    our_cards = []
    for card in ours.get("results", [])[:5]:
        product = by_id.get(card["product_id"])
        if product is None:
            continue
        close = bool(card.get("close_match"))
        exact = not close and not ours.get("no_match") and ours.get("relaxed") is None
        rendered = _card(product, exact=exact, close_match=close)
        rendered["relaxed"] = ours.get("relaxed")
        our_cards.append(rendered)
    close_count = sum(x["close_match"] for x in our_cards)
    our_result: dict[str, Any] = {
        "duration_ms": round(elapsed, 2), "results": our_cards,
        "exact_count": (int(ours.get("exact_count") or 0)
                        if not ours.get("no_match") and ours.get("relaxed") is None else 0),
        "close_match_count": close_count,
        "no_match": bool(ours.get("no_match")), "relaxed": ours.get("relaxed"),
        "clarify": ours.get("clarify"), "message": ours.get("message"),
        "run_id": ours.get("run_id"), "trace_url": ours.get("trace_url"),
    }
    return {"text": text, "filter": filter_result, "keyword": keyword_result, "ours": our_result}
