"""One command from a catalogue CSV to a searchable database.

  uv run python -m app.ingest new_catalogue.csv --db data/new.db
  uv run python -m app.ingest new_catalogue.csv --db data/new.db --no-tag     # catalogue only, no model calls

Steps: fetch missing product photos (parallel, retried, skipped if already on disk), load and normalise the
catalogue, tag every frame with a front photo through the configured vision model (resumable, hard cost cap),
then build the search index and print a summary. Run it again after a failure: finished work is skipped.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import catalog, search, tag_all
from app.llm import MissingKeyError

FETCH_WORKERS = 8
CAP = 2.0


def _urls(csv_path):
    seen = {}
    with open(csv_path, newline="", encoding="utf-8-sig", errors="replace") as f:
        for r in csv.DictReader(f):
            pid = (r.get("product_id") or "").strip()
            if pid and pid not in seen:
                seen[pid] = {"front": (r.get("image_url") or "").strip(), "side": (r.get("side_image_url") or "").strip()}
    return seen


def _fetch_one(job, tries=4):
    pid, view, url, dest = job
    if Path(dest).exists() and Path(dest).stat().st_size > 0 or catalog._bad_url(url):
        return "skipped" if not catalog._bad_url(url) else "bad_url"
    # Lenskart's CDN (Cloudflare) refuses Python HTTP clients with a 403 but serves curl, so photos come via curl.
    tmp = dest + ".part"
    for n in range(tries):
        p = subprocess.run(["curl", "-sSL", "--max-time", "40", "-o", tmp, "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        code = p.stdout.strip()
        if code == "200" and Path(tmp).exists() and Path(tmp).stat().st_size > 0:
            Path(tmp).replace(dest)
            return "ok"
        Path(tmp).unlink(missing_ok=True)
        if code.startswith("4") and code != "429":
            return "http_" + code
        time.sleep(1.5 ** n)
    return "failed"


def fetch_photos(csv_path, images_dir):
    Path(images_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(pid, v, u[v], str(Path(images_dir) / f"{pid}_{v}.jpg")) for pid, u in _urls(csv_path).items()
            for v in ("front", "side")]
    with ThreadPoolExecutor(FETCH_WORKERS) as ex:
        res = list(ex.map(_fetch_one, jobs))
    out = {}
    for r in res:
        out[r] = out.get(r, 0) + 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--db", default="data/app.db")
    ap.add_argument("--images", help="photo folder (default: images/ next to the database)")
    ap.add_argument("--no-tag", action="store_true", help="catalogue only: no photo tagging, no model calls")
    ap.add_argument("--cap", type=float, default=CAP, help="hard spend cap in USD for tagging")
    ap.add_argument("--workers", type=int, default=tag_all.WORKERS)
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    images = a.images or str(Path(a.db).parent / "images")
    summary = {"photos": fetch_photos(a.csv, images)}
    summary["catalogue"] = catalog.load_catalog(a.csv, a.db, images)
    if not summary["photos"].get("ok") and not summary["photos"].get("skipped"):
        print("No photos could be fetched (%s); tagging needs them. Check the network or the image_url columns."
              % summary["photos"], file=sys.stderr)
    if not a.no_tag:
        frames = [p for p in catalog.load_products(a.db) if p["front_path"]]
        try:
            res = tag_all.run(frames, db=a.db, workers=a.workers, cap=a.cap,
                              progress=str(Path(a.db).with_suffix(".progress.json")))
        except MissingKeyError as e:
            print("MODEL UNAVAILABLE:", e, file=sys.stderr)
            print("Catalogue and photos are loaded. Log in (aws login --profile hackathon) and run again, "
                  "or pass --no-tag.", file=sys.stderr)
            return 3
        summary["tagging"] = {k: res[k] for k in ("requested", "skipped_already_done", "status", "spend_usd",
                                                  "throttled", "failures")}
    eng = search.Engine(a.db)
    summary["indexed_frames"] = len(eng.index)
    summary["seconds"] = round(time.monotonic() - t0, 1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
