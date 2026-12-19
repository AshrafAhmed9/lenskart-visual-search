"""Bedrock tagging probe. Results go to data/bedrock_probe.db, never app.db.

  python -m app.bedrock_probe probe MODEL            # 1 front photo, prints the answer
  python -m app.bedrock_probe run MODEL [--rep N] [--n 20] [--workers 3]
  python -m app.bedrock_probe stats                  # latency and cost per model from traces
Uses the frame selection in app.codex_tagger (excludes the labelling sample). Blind: only the photo
and the schema prompt go to the model.
"""
import argparse
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import catalog, tagging
from app.codex_tagger import select_frames
from app.llm import BedrockLLM, LLMError, image_part

DB = "data/bedrock_probe.db"
DDL = """CREATE TABLE IF NOT EXISTS views (product_id TEXT, view TEXT, model TEXT, rep INTEGER, prompt TEXT,
  clean TEXT, error TEXT, PRIMARY KEY (product_id, view, model, rep, prompt))"""


def tag_one(llm, con, lock, model, pid, view, path, rep, prompt, system, tail):
    data = Path(path).read_bytes()
    clean, err = None, None
    for _ in range(2):
        try:
            raw = llm.call_json(f"tag_{view}", model, system, tagging.VIEW_TEXT[view] + tail,
                                [image_part(data)], tagging.SCHEMA, "frame_view", ref=pid)
        except LLMError as e:
            err = f"{e} {llm.last_error}"[:300]
            continue
        clean = tagging.validate_view(raw)
        if clean:
            err = None
            break
        err = "schema_mismatch"
    with lock:
        con.execute("INSERT OR REPLACE INTO views VALUES (?,?,?,?,?,?,?)",
                    (pid, view, model, rep, prompt, json.dumps(clean) if clean else None, err))
        con.commit()
    return clean, err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "run"])
    ap.add_argument("model")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--tail-file")
    a = ap.parse_args(argv)
    tail = Path(a.tail_file).read_text() if a.tail_file else tagging.USER_TAIL
    prods = {p["product_id"]: p for p in catalog.load_products("data/app.db")}
    ids, _ = select_frames(list(prods.values()))
    llm = BedrockLLM(DB, run_id=f"{a.cmd}-{a.model}-{a.rep}-{a.prompt}")
    con = sqlite3.connect(DB, check_same_thread=False)
    con.execute(DDL)
    lock = threading.Lock()
    if a.cmd == "probe":
        p = prods[ids[0]]
        print(ids[0], p["front_path"])
        c, e = tag_one(llm, con, lock, a.model, ids[0], "front", p["front_path"], 99, a.prompt, tagging.SYSTEM, tail)
        print(json.dumps(c), e, "spend", llm.spend())
        return 0
    jobs = [(i, v) for i in ids[:a.n] for v in ("front", "side")]
    t0 = time.monotonic()
    errs = []

    def one(j):
        i, v = j
        try:
            _, e = tag_one(llm, con, lock, a.model, i, v, prods[i][f"{v}_path"], a.rep, a.prompt, tagging.SYSTEM, tail)
        except Exception as ex:  # spend cap etc.
            e = type(ex).__name__ + str(ex)
        if e:
            errs.append((i, v, e))
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print(json.dumps({"calls": len(jobs), "errors": errs[:5], "n_err": len(errs),
                      "wall_s": round(time.monotonic() - t0, 1), "spend": llm.spend()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
