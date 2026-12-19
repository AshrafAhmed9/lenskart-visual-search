import json
import os
import threading
from pathlib import Path

from fastapi import Request, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app import catalog
from app import signals as _signals
from app.sampling import pick_sample

ROOT = Path(__file__).resolve().parent.parent
from app import config  # noqa: E402

DB = config.db_path()
LABELS = Path(os.environ.get("LABELS_PATH", str(ROOT / "data/labels.jsonl")))
DEFAULT_CSV = ROOT / "data/raw/odin_synthetic_customers_real_catalog.csv"

OPTIONS = {
    "transparency": ["opaque", "translucent", "transparent", "mixed"],
    "colour": ["black", "brown", "blue", "red", "pink", "purple", "green", "grey",
               "silver", "gold", "gunmetal", "white", "orange", "yellow", "tortoise",
               "clear", "multi"],
    "pastel": ["yes", "no", "unsure"],
    "shape": ["round", "oval", "square", "rectangle", "cat eye", "aviator",
              "geometric", "browline", "other"],
}
app = FastAPI()
_lock = threading.Lock()
_sample = None


def sample():
    global _sample
    if _sample is None:
        if not Path(DB).exists() and DEFAULT_CSV.exists():
            catalog.load_catalog(DEFAULT_CSV, DB, str(ROOT / "data/images"))
        _sample = pick_sample(catalog.load_products(DB))
    return _sample


def read_labels() -> dict:
    """Latest line per product wins."""
    out = {}
    if LABELS.exists():
        for line in LABELS.read_text().splitlines():
            try:
                d = json.loads(line)
                out[d["product_id"]] = d
            except (ValueError, KeyError):
                continue  # a torn last line must not break the page
    return out


class Label(BaseModel):
    product_id: str
    transparency: str
    colour: str
    pastel: str
    shape: str
    shape2: str | None = None


@app.get("/label", response_class=HTMLResponse)
def label_page():
    return (ROOT / "app/static/label.html").read_text()


@app.get("/economics", response_class=HTMLResponse)
def economics_page():
    return (ROOT / "app/static/economics.html").read_text()


@app.get("/api/items")
def items():
    labels = read_labels()
    s = sample()
    return {"options": OPTIONS,
            "items": [{**it, "label": labels.get(it["product_id"])} for it in s],
            "done": sum(1 for it in s if it["product_id"] in labels)}


@app.post("/api/label")
def save_label(lab: Label):
    ids = {it["product_id"]: it["split"] for it in sample()}
    if lab.product_id not in ids:
        raise HTTPException(404, "not in sample")
    for k in OPTIONS:
        if getattr(lab, k) not in OPTIONS[k]:
            raise HTTPException(422, f"bad {k}")
    if lab.shape2 is not None and lab.shape2 not in OPTIONS["shape"]:
        raise HTTPException(422, "bad shape2")
    rec = {**lab.model_dump(), "split": ids[lab.product_id]}
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(LABELS, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return {"ok": True, "done": len(read_labels())}


@app.get("/img/{product_id}/{view}")
def img(product_id: str, view: str):
    if view not in ("front", "side") or product_id not in {i["product_id"] for i in sample()}:
        raise HTTPException(404)
    con = catalog.connect(DB)
    row = con.execute(f"SELECT {view}_path FROM products WHERE product_id=?", (product_id,)).fetchone()
    con.close()
    if not row or not row[0] or not Path(row[0]).is_file():
        raise HTTPException(404)
    return FileResponse(row[0])


# ---------------------------------------------------------------- shopper search
import re  # noqa: E402

from app import trace as _trace  # noqa: E402
from app.search import Engine  # noqa: E402

_engine = None
_engine_lock = threading.Lock()
SHOPPER_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def engine() -> Engine:
    """Built on first use. No model client is attached: parsing is the deterministic parser and the
    vision check is off until spending is approved."""
    global _engine
    with _engine_lock:
        if _engine is None:
            if not Path(DB).exists() and DEFAULT_CSV.exists():
                catalog.load_catalog(DEFAULT_CSV, DB, str(ROOT / "data/images"))
            _engine = Engine(DB)
        return _engine


class SearchIn(BaseModel):
    text: str
    shopper_id: str | None = None
    face_shape: str | None = None
    size: str | None = None
    rx: dict | None = None


class FeedbackIn(BaseModel):
    run_id: str
    product_id: str
    kind: str
    note: str | None = ""
    shopper_id: str | None = None


def _shopper(v):
    if v is not None and not SHOPPER_ID.match(v):
        raise HTTPException(422, "bad shopper_id")
    return v


def _signed_in(request):
    try:
        from app.ops import _role
        return _role(request) == "catalogue"
    except Exception:  # noqa: BLE001  ops page not mounted: treat as signed out
        return False


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "app/static/index.html").read_text()


@app.post("/api/search")
def api_search(q: SearchIn, request: Request):
    text = q.text.strip()
    if not text or len(text) > 500:
        raise HTTPException(422, "text must be 1 to 500 characters")
    if q.size is not None and q.size not in ("small", "medium", "large"):
        raise HTTPException(422, "size must be small, medium or large")
    if q.face_shape is not None and q.face_shape.lower() not in ("round", "square", "oval", "heart", "oblong"):
        raise HTTPException(422, "bad face_shape")
    shopper = _shopper(q.shopper_id)
    result = engine().search(text, shopper, q.face_shape, q.size, q.rx, signed_in=_signed_in(request))
    try:
        result["refinement"] = _signals.observe_search(DB, shopper, result)
    except Exception:  # noqa: BLE001  signals must never make search fail
        result["refinement"] = None
    return result


@app.post("/api/search/photo")
async def api_search_photo(request: Request, file: UploadFile = File(...), text: str = Form(""), shopper_id: str | None = Form(None),
                           face_shape: str | None = Form(None), size: str | None = Form(None),
                           rx: str | None = Form(None)):
    from starlette.concurrency import run_in_threadpool
    from app import embed
    text = text.strip()
    if len(text) > 500:
        raise HTTPException(422, "text must be at most 500 characters")
    if size not in (None, "", "small", "medium", "large"):
        raise HTTPException(422, "size must be small, medium or large")
    if face_shape and face_shape.lower() not in ("round", "square", "oval", "heart", "oblong"):
        raise HTTPException(422, "bad face_shape")
    try:
        rxd = json.loads(rx) if rx else None
        if rxd is not None and not isinstance(rxd, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(422, "rx must be a JSON object")
    data = await file.read(embed.MAX_BYTES + 1)
    if not embed.available():
        raise HTTPException(503, "Photo search is not available on this server (image model missing). "
                                 "Text search still works.")
    try:
        img = await run_in_threadpool(embed.decode_upload, data)
    except embed.PhotoError as e:
        raise HTTPException(422, str(e))
    eng = engine()
    signed = _signed_in(request)
    try:
        return await run_in_threadpool(lambda: eng.search(text, _shopper(shopper_id), face_shape or None,
                                                          size or None, rxd, photo=img,
                                                          signed_in=signed))
    except RuntimeError as e:
        raise HTTPException(503, f"Photo search is not available right now. Text search still works. ({e})")


@app.post("/api/feedback")
def api_feedback(f: FeedbackIn):
    if f.kind not in ("like", "reject", "wrong"):
        raise HTTPException(422, "kind must be like, reject or wrong")
    e = engine()
    if f.product_id not in e.index.pos:
        raise HTTPException(404, "unknown product")
    shopper = _shopper(f.shopper_id)
    result = e.feedback(f.run_id, f.product_id, f.kind, (f.note or "")[:500], shopper)
    try:
        _signals.observe_feedback(DB, shopper, f.run_id, f.product_id, f.kind)
    except Exception:  # noqa: BLE001  behavior analytics are best effort
        pass
    return result


@app.get("/control/api/signals")
def control_signals(request: Request):
    if not _signed_in(request):
        raise HTTPException(403, "reviewer sign-in required")
    return _signals.control_items(DB)


@app.get("/api/trace/{run_id}")
def api_trace(run_id: str, request: Request):
    import sqlite3
    con = sqlite3.connect(DB, timeout=30)
    try:
        run = _trace.get_run(con, run_id)
    finally:
        con.close()
    if not run["steps"] and not run["model_calls"]:
        raise HTTPException(404, "no such run")
    return run if _signed_in(request) else _trace.redact(run)


@app.get("/api/customers/{cid}")
def api_customer(cid: str, request: Request):
    c = engine().customer(cid)
    if not c:
        raise HTTPException(404, "no such customer")
    if _signed_in(request):
        return c
    return {"customer_id": c["customer_id"], "face_shape": c["face_shape"]}  # no prescription, purchases or memory


@app.get("/photo/{product_id}/{view}")
def photo(product_id: str, view: str):
    e = engine()
    if view not in ("front", "side") or product_id not in e.index.pos:
        raise HTTPException(404)
    p = e.index.rows[e.index.pos[product_id]].get(f"{view}_path")
    if not p or not Path(p).is_file():
        raise HTTPException(404)
    return FileResponse(p)


try:  # say what is left of the runtime model budget when the server starts
    from app import llm as _llm
    print("Runtime model budget:", _llm.budget(DB, _llm.BEDROCK_CAP_USD if _llm.provider() == "bedrock" else None))
except Exception as _e:  # noqa: BLE001  informational only
    print("budget unavailable:", type(_e).__name__)
from app.judge import router as _judge_router
app.include_router(_judge_router)
try:  # the ops page is built separately; mount it when it is there
    from app.ops import router as _ops_router
    app.include_router(_ops_router)
except Exception as _e:  # noqa: BLE001
    print("ops router not mounted:", type(_e).__name__)
try:  # the control room screen (live repair view); optional like the ops page
    from app.control import router as _control_router
    app.include_router(_control_router)
except Exception as _e:  # noqa: BLE001
    print("control router not mounted:", type(_e).__name__)
from app.alternatives import router as _alternatives_router
app.include_router(_alternatives_router)
from app.compare import router as _compare_router
app.include_router(_compare_router)


CURATED = [
    {"title": "Fine metal", "query": "thin metal frames"},
    {"title": "Clear & crystal", "query": "clear frames"},
    {"title": "Cat eye", "query": "cat eye frames"},
]


@app.get("/api/browse")
def api_browse():
    """Fixed, trace-free browse cards; these are not shopper searches or demand signals."""
    from app.compare import _trace_only_engine

    deterministic = _trace_only_engine(engine())
    items = []
    for group in CURATED:
        result = deterministic.search(group["query"], k=10, trace_on=False)
        card = next((c for c in result.get("results", [])
                     if not c.get("close_match") and c.get("photo")
                     and c["product_id"] in deterministic.index.pos
                     and deterministic.index.rows[deterministic.index.pos[c["product_id"]]].get("front_path")
                     and Path(deterministic.index.rows[deterministic.index.pos[c["product_id"]]]["front_path"]).is_file()),
                    None)
        items.append({"title": group["title"], "query": group["query"],
                      "item": ({"photo": card["photo"], "name": card["name"], "price": card["price"],
                                "product_id": card["product_id"]} if card else None)})
    return {"items": items}
