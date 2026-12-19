"""Add image_hashes to legacy tag evidence by hashing the local photo files. No network, no model calls.

    uv run python scripts/backfill_image_hashes.py data/app_tagged.db data/demo_live.db

Rows that already carry image_hashes are left alone. Frames whose photo files are missing stay
unhashed, and the publish path sends those to the review queue instead of trusting them.
"""
import hashlib
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _hash(path):
    if not path:
        return None
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    try:
        with open(full, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def backfill(db):
    con = sqlite3.connect(db)
    paths = {p: (f, s) for p, f, s in con.execute("SELECT product_id,front_path,side_path FROM products")}
    stats = {"rows": 0, "frames": 0, "no_files": 0, "identical_pairs": 0}
    tables = [t for t in ("tags", "tag_candidates") if
              con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone()]
    seen = set()
    for table in tables:
        for pid, trait, ev in con.execute("SELECT product_id,trait,evidence FROM %s WHERE source!='catalogue'" % table).fetchall():
            try:
                e = json.loads(ev)
            except (TypeError, ValueError):
                continue
            if not isinstance(e, dict) or e.get("image_hashes") or pid not in paths:
                continue
            fh, sh = (_hash(p) for p in paths[pid])
            if not fh and not sh:
                if pid not in seen:
                    stats["no_files"] += 1
                    seen.add(pid)
                continue
            e["image_hashes"] = {"front": (fh or "")[:16], "side": (sh or "")[:16]}
            if fh and fh == sh:
                e.setdefault("flag", "side_photo_identical_to_front")
                if pid not in seen:
                    stats["identical_pairs"] += 1
            if pid not in seen:
                stats["frames"] += 1
                seen.add(pid)
            con.execute("UPDATE %s SET evidence=? WHERE product_id=? AND trait=?" % table, (json.dumps(e), pid, trait))
            stats["rows"] += 1
    con.commit()
    con.close()
    return stats


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(d, backfill(d))
