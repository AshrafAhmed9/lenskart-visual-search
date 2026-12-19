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


VISUAL = {"transparency", "pastel", "in_between_shape", "style"}
LABEL_FIELDS = {"transparency", "colour", "pastel", "shape", "shape_blend"}


def _cond_ok(cond, lab):
    """Does a human label satisfy this condition? None when the label cannot say."""
    f, v = cond["field"], cond["values"]
    if f in ("color", "colour"):
        return lab["colour"] in v or (lab["colour"] == "clear" and "transparent" in v)
    if f == "transparency":
        return lab["transparency"] in v
    if f == "pastel":
        return None if lab["pastel"] == "unsure" else (lab["pastel"] == "yes") == ("yes" in v)
    if f == "shape":
        names = {x.replace("_", " ") for x in v}
        return lab["shape"] in names or (lab.get("shape2") in names)
    if f == "shape_blend":
        pairs = {frozenset(x.replace("_", " ") for x in b.split("-")) for b in v}
        return bool(lab.get("shape2")) and frozenset((lab["shape"], lab["shape2"])) in pairs
    return None


def human_judge(q, returned, labels):
    """Score a visual query's returned frames against human labels. A frame without a label is unjudged.
    Style/occasion queries are never scored here: they are opinions, judged blind (see --judging-list)."""
    if q["category"] not in VISUAL or q["category"] == "style" or not labels:
        return None
    conds = [(c, True) for c in q["must"] if c["field"] in LABEL_FIELDS | {"color"}] + \
            [(c, False) for c in q["avoid"] if c["field"] in LABEL_FIELDS | {"color"}]
    judged = hits = 0
    for pid in returned:
        lab = labels.get(pid)
        if not lab:
            continue
        res = [(_cond_ok(c, lab), want) for c, want in conds]
        if any(r is None for r, _ in res):
            continue
        judged += 1
        hits += all(r == want for r, want in res)
    return {"judged": judged, "hits": hits, "unjudged": len(returned) - judged}


def evaluate(system, queries, products, labels=None):
    out = []
    for q in queries:
        if hasattr(system, "exact_only"):
            system.exact_only = is_scorable(q)  # the catalogue scorer counts exact matches; near frames are for shoppers
        t = time.perf_counter()
        res = system.search(q["text"])
        ms = (time.perf_counter() - t) * 1000
        if not isinstance(res, SearchResult):
            raise TypeError("search() must return SearchResult")
        s = score_query(q, res, products)
        out.append({"id": q["id"], "category": q["category"], "split": q["split"],
                    "returned_ids": [] if res.no_match else res.ids[:TOP_K],
                    "no_match": res.no_match, "latency_ms": ms, "scored": s is not None,
                    "human": human_judge(q, [] if res.no_match else res.ids[:TOP_K], labels),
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
            "per_category": per_cat, "human": human_summary(rows)}


def human_summary(rows):
    hs = [r["human"] for r in rows if r.get("human")]
    unj = sum(len(r["returned_ids"]) for r in rows if r["category"] in VISUAL and r["category"] != "style"
              and not r.get("human"))
    return {"queries": len(hs), "judged": sum(h["judged"] for h in hs), "hits": sum(h["hits"] for h in hs),
            "unjudged": sum(h["unjudged"] for h in hs) + unj}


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
    h = s.get("human")
    if h and h["queries"]:
        print(f"\nVisual queries vs human labels: {h['hits']}/{h['judged']} returned frames judged right "
              f"({h['queries']} queries); {h['unjudged']} returned frames unjudged (no label).")
    elif h is not None:
        print("\nVisual queries vs human labels: none labelled yet; all visual results unjudged.")
    print("\n" + NOTE)


def build_judging_list(db, products, queries, out_dir, seed=20261219):
    """Top 5 from keyword, filter and ours for every visual query, merged per query, deduplicated, shuffled.
    pool.json is what a judge sees (query text and frame ids only); pool.key.json says which system returned what."""
    from eval.ours import OursSearch
    systems = {"keyword": SYSTEMS["keyword"](products), "filter": SYSTEMS["filter"](products),
               "ours": OursSearch(db)}
    rng = random.Random(seed)
    pool, key, ranks = [], {}, {}
    for q in queries:
        if q["category"] not in VISUAL:
            continue
        got, rk = {}, {}
        for name, sysm in systems.items():
            r = sysm.search(q["text"])
            rk[name] = [] if r.no_match else list(r.ids[:TOP_K])
            for pid in rk[name]:
                got.setdefault(pid, []).append(name)
        have_photo = {p["product_id"] for p in products if p.get("front_path") and p.get("side_path")}
        ids = sorted(x for x in got if x in have_photo)  # a judge can only judge what has photos
        rng.shuffle(ids)
        pool.append({"query_id": q["id"], "query": q["text"], "frames": ids})
        key[q["id"]] = {"systems": {pid: got[pid] for pid in ids}, "ranked": rk}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "pool.json").write_text(json.dumps(pool, indent=1))
    (Path(out_dir) / "pool.key.json").write_text(json.dumps(key, indent=1))
    print(f"Wrote {len(pool)} queries, {sum(len(p['frames']) for p in pool)} frames to {out_dir}/pool.json "
          f"(system key in pool.key.json: do not show it to judges).")


def build_judging_v2(db, products, queries, out_dir):
    """Second round: our current top 5 per visual query, minus every (query, frame) pair already in pool.json.
    pool_v2.json is what the judge sees (only the new frames). pool_v2.key.json is the whole key: the first round's
    keyword and filter lists as they were, plus our new top 5 (so eval.judged scores both rounds together)."""
    from eval.ours import OursSearch
    out = Path(out_dir)
    old_pool = json.loads((out / "pool.json").read_text())
    old_key = json.loads((out / "pool.key.json").read_text())
    seen = {(p["query_id"], f) for p in old_pool for f in p["frames"]}
    ours = OursSearch(db)
    have_photo = {p["product_id"] for p in products if p.get("front_path") and p.get("side_path")}
    rng = random.Random(20261220)
    pool, key = [], {}
    for q in queries:
        if q["category"] not in VISUAL or q["id"] not in old_key:
            continue
        r = ours.search(q["text"])
        top = [] if r.no_match else list(r.ids[:TOP_K])
        k = json.loads(json.dumps(old_key[q["id"]]))
        for pid, names in k["systems"].items():  # forget the old "ours" tags, they are replaced below
            if "ours" in names:
                names.remove("ours")
        k["systems"] = {pid: n for pid, n in k["systems"].items() if n}
        for pid in top:
            k["systems"].setdefault(pid, []).append("ours")
        k["ranked"]["ours"] = top
        key[q["id"]] = k
        new = sorted(x for x in top if (q["id"], x) not in seen and x in have_photo)
        rng.shuffle(new)
        if new:
            pool.append({"query_id": q["id"], "query": q["text"], "frames": new})
    (out / "pool_v2.json").write_text(json.dumps(pool, indent=1))
    (out / "pool_v2.key.json").write_text(json.dumps(key, indent=1))
    print(f"Wrote {len(pool)} queries, {sum(len(p['frames']) for p in pool)} new frames to {out}/pool_v2.json "
          f"(judge them at /judge?pool=v2; full key in pool_v2.key.json: do not show it to judges).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS) + ["ours"], required=True)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--queries", default=str(QUERIES))
    ap.add_argument("--out", default="data/runs")
    ap.add_argument("--labels", default="data/labels.jsonl", help="human labels; judged where a returned frame has one")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--judging-list", metavar="DIR", help="write a blind pooled judging list there and stop")
    ap.add_argument("--judging-v2", metavar="DIR", help="write pool_v2.json (new frames only) next to DIR/pool.json and stop")
    a = ap.parse_args()
    products = load_products(a.db)
    queries = load_queries(a.queries)
    if a.judging_list:
        build_judging_list(a.db, products, queries, a.judging_list)
        return
    if a.judging_v2:
        build_judging_v2(a.db, products, queries, a.judging_v2)
        return
    labels = {}
    if not a.no_labels and Path(a.labels).exists():
        from eval.tag_accuracy import read_labels
        labels = read_labels(a.labels)
    if a.system == "ours":
        from eval.ours import OursSearch
        system = OursSearch(a.db)
    else:
        system = SYSTEMS[a.system](products)
    rows = evaluate(system, queries, products, labels)
    s = summarise(rows)
    report(a.system, s)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"{a.system}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"system": a.system, "summary": s, "queries": rows, "note": NOTE}, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
