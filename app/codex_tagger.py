"""Tag frame photos through the local Codex CLI (existing login, no API key).

Each call runs read-only in a fresh empty temp dir that holds only the photos
for that call, renamed to a.jpg, b.jpg. Codex never sees the repo, product ids
or catalogue text. Schema, prompt, validation and merge come from app.tagging.

Usage:
  python -m app.codex_tagger probe             # 1 photo, prints the answer
  python -m app.codex_tagger run               # 20 frames, resumable
  python -m app.codex_tagger extras            # 6-in-one-call and 5 repeats
"""
import argparse
import copy
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import catalog, pixels, tagging
from app.sampling import pick_sample
from app.tagging import SCHEMA, SYSTEM, USER_TAIL, VIEW_TEXT

MODEL = "gpt-6-luna"
EFFORT = "low"
SOURCE = "codex"
CODEX_DB = "data/codex_tags.db"
APP_DB = "data/app.db"
TIMEOUT = 240
MAX_PARALLEL = 3
MAX_FRAMES = 20
NAMED = ["SYN-P7c53ec6677fd4ea8", "SYN-Pa8b26b274be24599", "SYN-Pf5e9c5623c2546d3", "SYN-Pe9ccfdc1721f4cb1",
         "SYN-Pff5837c662df47f0", "SYN-Pe37b583c52df417c", "SYN-Pbcf2cfe7d0494773", "SYN-P402870843a024786"]

DDL = """
CREATE TABLE IF NOT EXISTS codex_views (
  product_id TEXT, view TEXT, kind TEXT, rep INTEGER, image_hash TEXT, model TEXT,
  raw TEXT, clean TEXT, seconds REAL, error TEXT, created_at REAL,
  PRIMARY KEY (image_hash, model, kind, rep)
);
"""

MULTI_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["frames"],
    "properties": {"frames": {"type": "array", "items": {
        **{k: copy.deepcopy(v) for k, v in SCHEMA.items() if k not in ("required", "properties")},
        "required": ["image"] + SCHEMA["required"],
        "properties": {"image": {"type": "string"}, **copy.deepcopy(SCHEMA["properties"])}}}},
}


class CodexError(Exception):
    pass


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _prompt(view, names):
    head = SYSTEM + " You have no tools to use: do not run commands or read files, just look at the attached image"
    if len(names) == 1:
        return f"{head}. {VIEW_TEXT[view]}{USER_TAIL}"
    return (f"{head}s. Each is a separate frame, named {', '.join(names)} in attachment order. {VIEW_TEXT[view]} "
            f"Return one entry per image in 'frames', with 'image' set to its file name.{USER_TAIL}")


def codex_call(images, view, model=MODEL, timeout=TIMEOUT):
    """images: list of byte strings. Returns (parsed_json, seconds). Raises CodexError."""
    names = [f"{chr(97 + i)}.jpg" for i in range(len(images))]
    schema = SCHEMA if len(images) == 1 else MULTI_SCHEMA
    with tempfile.TemporaryDirectory(prefix="codexcall_") as tmp:
        d = Path(tmp) / "photos"
        d.mkdir()
        for n, b in zip(names, images):
            (d / n).write_bytes(b)
        sch, out = Path(tmp) / "schema.json", Path(tmp) / "out.json"
        sch.write_text(json.dumps(schema))
        cmd = ["codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{EFFORT}"', "-s", "read-only",
               "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
               "-C", str(d), "--output-schema", str(sch), "-o", str(out), "--color", "never"]
        for n in names:
            cmd += ["-i", str(d / n)]
        cmd += ["--", _prompt(view, names)]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise CodexError(f"timeout after {timeout}s")
        secs = time.monotonic() - t0
        if p.returncode != 0 or not out.exists():
            raise CodexError(f"exit {p.returncode}: {(p.stderr or p.stdout)[-400:]}")
        try:
            return json.loads(out.read_text()), secs
        except json.JSONDecodeError:
            raise CodexError("bad_json: " + out.read_text()[:200])


# ---------------------------------------------------------------- storage
class CodexStore(tagging.Store):
    def __init__(self, path=CODEX_DB):
        super().__init__(path)
        self.con.executescript(DDL)

    def view_row(self, h, kind="single", rep=0, model=MODEL):
        with self.lock:
            r = self.con.execute("SELECT clean, raw, seconds FROM codex_views WHERE image_hash=? AND model=? "
                                 "AND kind=? AND rep=?", (h, model, kind, rep)).fetchone()
        return {"clean": json.loads(r[0]) if r[0] else None, "raw": json.loads(r[1]), "seconds": r[2]} if r else None

    def put_view(self, pid, view, kind, rep, h, raw, clean, secs, error=None):
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO codex_views VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (pid, view, kind, rep, h, MODEL, json.dumps(raw), json.dumps(clean) if clean else None,
                              secs, error, time.time()))
            self.con.commit()


def tag_view(store, pid, view, data, kind="single", rep=0):
    """One photo, one call. Resumable: a stored valid answer is reused. Returns (clean, seconds)."""
    h = _sha(data)
    hit = store.view_row(h, kind, rep)
    if hit and hit["clean"]:
        return hit["clean"], hit["seconds"]
    raw, secs, err = None, 0.0, None
    for _ in range(2):
        try:
            raw, s = codex_call([data], view)
            secs += s
        except CodexError as e:
            err = str(e)
            if "timeout" in err or "usage" in err.lower() or "login" in err.lower():
                break
            continue
        clean = tagging.validate_view(raw)
        if clean:
            store.put_view(pid, view, kind, rep, h, raw, clean, secs)
            return clean, secs
        err = "schema_mismatch"
    store.put_view(pid, view, kind, rep, h, raw or {}, None, secs, err)
    raise CodexError(f"{pid} {view}: {err}")


def tag_multi(store, items, view):
    """items: [(pid, bytes)] in one call. Stores kind='multi'. Returns ({pid: clean}, seconds)."""
    raw, secs = codex_call([b for _, b in items], view)
    by_name = {f["image"]: f for f in raw.get("frames", []) if isinstance(f, dict)}
    out = {}
    for i, (pid, data) in enumerate(items):
        f = by_name.get(f"{chr(97 + i)}.jpg")
        clean = tagging.validate_view(f) if f else None
        store.put_view(pid, view, "multi", 0, _sha(data), f or {}, clean, secs / len(items),
                       None if clean else "missing_or_invalid")
        if clean:
            out[pid] = clean
    return out, secs


def tag_frame(store, prod):
    """Front and side in separate calls, merged by app.tagging. Saves rows with source 'codex'."""
    fd, sd = Path(prod["front_path"]).read_bytes(), Path(prod["side_path"]).read_bytes()
    pid = prod["product_id"]
    front, fs = tag_view(store, pid, "front", fd)
    side, ss = tag_view(store, pid, "side", sd)
    pf = tagging._safe_measure(prod["front_path"], "front")
    ps = tagging._safe_measure(prod["side_path"], "side")
    rows = tagging.merge_frame(front, side, pf, ps)
    for r in rows.values():
        r["source"], r["model"] = SOURCE, MODEL
        r["evidence"]["codex_seconds"] = {"front": round(fs, 1), "side": round(ss, 1)}
    store.save_tags(pid, rows, _sha(f"{MODEL}|{_sha(fd)}|{_sha(sd)}".encode()))
    return {"pid": pid, "front_s": fs, "side_s": ss}


# ---------------------------------------------------------------- selection
def select_frames(products, n=MAX_FRAMES):
    """Named frames first, one purple, then varied colours. Never anything in the labelling sample."""
    banned = {s["product_id"] for s in pick_sample(products)}
    ok = {p["product_id"]: p for p in products
          if p["front_path"] and p["side_path"] and p["product_id"] not in banned}
    chosen = [i for i in NAMED if i in ok]
    by_col = {}
    for pid, p in sorted(ok.items()):
        by_col.setdefault(p["color"] or "", []).append(pid)
    # purple first, then colours in order of rarity so the set is varied
    order = ["purple"] + sorted((c for c in by_col if c not in ("purple", "")), key=lambda c: len(by_col[c]))
    while len(chosen) < n and any(by_col.get(c) for c in order):
        for c in order:
            for pid in by_col.get(c, []):
                if pid not in chosen:
                    chosen.append(pid)
                    break
            if len(chosen) >= n:
                break
        else:
            continue
        break
    return chosen[:n], [i for i in NAMED if i not in ok]


def run(store, products, workers=MAX_PARALLEL):
    errors, times = [], []
    lock = threading.Lock()

    def one(p):
        try:
            r = tag_frame(store, p)
            with lock:
                times.append(r)
        except (CodexError, OSError) as e:
            with lock:
                errors.append(str(e))

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(workers, MAX_PARALLEL)) as ex:
        list(ex.map(one, products))
    return {"frames": len(times), "errors": errors, "wall_s": round(time.monotonic() - t0, 1)}


def _frames(ids):
    prods = {p["product_id"]: p for p in catalog.load_products(APP_DB)}
    return [prods[i] for i in ids]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "run", "extras", "select"])
    a = ap.parse_args(argv)
    prods = catalog.load_products(APP_DB)
    ids, missing = select_frames(prods)
    if a.cmd == "select":
        print(json.dumps({"ids": ids, "excluded_named": missing}))
        return 0
    store = CodexStore()
    by = {p["product_id"]: p for p in prods}
    if a.cmd == "probe":
        data = Path(by[ids[0]]["front_path"]).read_bytes()
        clean, secs = tag_view(store, ids[0], "front", data)
        print(json.dumps({"seconds": round(secs, 1), "clean": clean}))
    elif a.cmd == "run":
        print(json.dumps(run(store, [by[i] for i in ids])))
    else:
        sub = ids[:6]
        items = [(i, Path(by[i]["front_path"]).read_bytes()) for i in sub]
        out, secs = tag_multi(store, items, "front")
        print(json.dumps({"multi_seconds": round(secs, 1), "returned": len(out)}))
        for i in ids[:5]:
            data = Path(by[i]["front_path"]).read_bytes()
            t = time.monotonic()
            tag_view(store, i, "front", data, kind="single", rep=1)
            print(i, round(time.monotonic() - t, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
