"""Photo search check: each frame's 3/4 (side) photo is the query; is its own front photo in the top 1/5/10?

Products that share an image URL count as correct for each other. These are catalogue photos on a clean
background, so this is easier than a shopper's own picture.

  uv run python -m eval.photo_retrieval [--db data/app.db]
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from app import embed


def run(db, ks=(1, 5, 10)):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT product_id,front_path,side_path,image_url FROM products "
                       "WHERE front_path IS NOT NULL AND side_path IS NOT NULL ORDER BY product_id").fetchall()
    ids = [r[0] for r in rows]
    front = embed.frame_embeddings({r[0]: r[1] for r in rows})
    gallery = np.stack([front[p] for p in ids])
    queries = embed.embed([embed.decode_upload(Path(r[2]).read_bytes()) for r in rows])
    sims = queries @ gallery.T
    url = [r[3] for r in rows]
    hits = {k: 0 for k in ks}
    for i in range(len(ids)):
        order = np.argsort(-sims[i], kind="stable")
        good = [j for j in range(len(ids)) if j == i or (url[i] and url[j] == url[i])]
        pos = min(int(np.nonzero(order == j)[0][0]) for j in good)
        for k in ks:
            hits[k] += pos < k
    return {"n": len(ids), "hits": hits, "model": embed.MODEL_NAME}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/app.db")
    r = run(ap.parse_args().db)
    print(json.dumps(r))
    for k, h in r["hits"].items():
        print(f"top-{k}: {h}/{r['n']} = {h / r['n']:.3f}")
