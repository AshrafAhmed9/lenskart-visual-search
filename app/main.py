import json
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app import catalog
from app.sampling import pick_sample

ROOT = Path(__file__).resolve().parent.parent
DB = os.environ.get("APP_DB", str(ROOT / "data/app.db"))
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
