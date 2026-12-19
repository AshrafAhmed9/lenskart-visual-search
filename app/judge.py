"""Blind judging page. Shows one query and one frame (front and side photo) at a time.
The system, its rank, the product name and every catalogue field stay hidden: the page only ever receives the
query text and a product id from data/judging/pool.json. Answers append to data/judgments.jsonl.
"""
import json
import os
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
POOL = Path(os.environ.get("JUDGE_POOL", ROOT / "data/judging/pool.json"))
OUT = Path(os.environ.get("JUDGMENTS_PATH", ROOT / "data/judgments.jsonl"))
router = APIRouter()
_lock = threading.Lock()


def _items():
    pool = json.loads(POOL.read_text())
    return [{"query_id": q["query_id"], "query": q["query"], "product_id": pid} for q in pool for pid in q["frames"]]


def _answers():
    out = {}
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            try:
                d = json.loads(line)
                out[(d["query_id"], d["product_id"])] = d["answer"]
            except (ValueError, KeyError):
                continue
    return out


@router.get("/judge", response_class=HTMLResponse)
def page():
    return (ROOT / "app/static/judge.html").read_text()


@router.get("/api/judge/items")
def items():
    ans = _answers()
    its = _items()
    for it in its:
        it["answer"] = ans.get((it["query_id"], it["product_id"]))
    return {"items": its, "done": sum(1 for it in its if it["answer"])}


@router.post("/api/judge")
def save(body: dict):
    key = (body.get("query_id"), body.get("product_id"))
    if body.get("answer") not in ("y", "n", "u") or key not in {(i["query_id"], i["product_id"]) for i in _items()}:
        raise HTTPException(422, "bad answer")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(OUT, "a") as f:
        f.write(json.dumps({"query_id": key[0], "product_id": key[1], "answer": body["answer"], "ts": time.time()}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return {"ok": True, "done": len(_answers())}
