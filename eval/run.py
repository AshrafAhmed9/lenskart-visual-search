"""Run one search system over eval/queries.jsonl and score it.

  uv run python -m eval.run --system keyword|filter [--db data/app.db]
"""
import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.catalog import DEFAULT_DB, load_products
from eval.baselines import SYSTEMS
from eval.core import SearchResult, TOP_K, is_scorable, score_query

QUERIES = Path(__file__).parent / "queries.jsonl"
NOTE = ("NOTE: catalogue-settled scores are measured against the catalogue's own fields, "
        "so they favour the filter baseline. Visual conditions (pastel, transparency, "
        "in-between shape) are unscored until human labels or judgments exist.")


def load_queries(path=QUERIES):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def bootstrap(per_query, stat, n=2000, seed=1):
    """95% percentile interval of stat(list of per-query dicts)."""
    if not per_query:
        return None
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(per_query) for _ in per_query]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def p5(rows):
    ret = sum(r["returned"] for r in rows)
    return sum(r["hits"] for r in rows) / ret if ret else 0.0


def succ(rows):
    return sum(r["success"] for r in rows) / len(rows)


def evaluate(system, queries, products):
    out = []
    for q in queries:
        t = time.perf_counter()
        res = system.search(q["text"])
        ms = (time.perf_counter() - t) * 1000
        if not isinstance(res, SearchResult):
            raise TypeError("search() must return SearchResult")
        s = score_query(q, res, products)
        out.append({"id": q["id"], "category": q["category"], "split": q["split"],
                    "returned_ids": [] if res.no_match else res.ids[:TOP_K],
                    "no_match": res.no_match, "latency_ms": ms, "scored": s is not None,
                    **(s or {})})
    return out


def summarise(rows):
    scored = [r for r in rows if r["scored"]]
    cats = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r)
    per_cat = {}
    for c, rs in cats.items():
        sc = [r for r in rs if r["scored"]]
        per_cat[c] = {
            "queries": len(rs), "unscored": len(rs) - len(sc),
            "success": f"{sum(r['success'] for r in sc)}/{len(sc)}" if sc else None,
            "precision_at_5": f"{sum(r['hits'] for r in sc)}/{sum(r['returned'] for r in sc)}" if sc else None}
    lat = sorted(r["latency_ms"] for r in rows)
    ci_s, ci_p = bootstrap(scored, succ), bootstrap(scored, p5)
    return {"scored": len(scored), "unscored": len(rows) - len(scored),
            "success": sum(r["success"] for r in scored),
            "success_rate": succ(scored) if scored else None, "success_ci95": ci_s,
            "precision_at_5": p5(scored) if scored else None, "precision_ci95": ci_p,
            "latency_ms_median": statistics.median(lat),
            "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
            "per_category": per_cat}


def report(name, s):
    print(f"\nSystem: {name}")
    print(f"{'category':18}{'success':>10}{'precision@5':>14}  unscored (needs labels)")
    for c, v in s["per_category"].items():
        un = f"{v['unscored']}/{v['queries']} unscored, needs labels" if v["unscored"] else ""
        print(f"{c:18}{(v['success'] or '-'):>10}{(v['precision_at_5'] or '-'):>14}  {un}")
    if s["scored"]:
        print(f"\nOverall success      {s['success']}/{s['scored']} = {s['success_rate']:.2f}"
              f"  95% CI [{s['success_ci95'][0]:.2f}, {s['success_ci95'][1]:.2f}]")
        print(f"Overall precision@5  {s['precision_at_5']:.2f}"
              f"  95% CI [{s['precision_ci95'][0]:.2f}, {s['precision_ci95'][1]:.2f}]")
    print(f"Unscored queries     {s['unscored']}")
    print(f"Latency ms           median {s['latency_ms_median']:.1f}, p95 {s['latency_ms_p95']:.1f}")
    print("\n" + NOTE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS) + ["ours"], required=True)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--queries", default=str(QUERIES))
    ap.add_argument("--out", default="data/runs")
    a = ap.parse_args()
    products = load_products(a.db)
    queries = load_queries(a.queries)
    if a.system == "ours":
        from eval.ours import OursSearch
        system = OursSearch(a.db)
    else:
        system = SYSTEMS[a.system](products)
    rows = evaluate(system, queries, products)
    s = summarise(rows)
    report(a.system, s)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"{a.system}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"system": a.system, "summary": s, "queries": rows, "note": NOTE}, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
