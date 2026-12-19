"""Score each system from blind human judgments of the pooled list.

  uv run python -m eval.judged [--pool data/judging] [--judgments data/judgments.jsonl ...]

Round two: pool_v2.key.json (if present) replaces pool.key.json. Answers merge by (query_id, product_id) across
every --judgments file and across both rounds, so old answers carry over for frames that appear again.

The judge saw only the query and the photos. This script reads the hidden key (pool.key.json) to learn
which system returned which frame at which rank. Per system, over the visual and style queries:
success = at least 4 of the top 5 judged yes; precision@5 = yes / frames returned; dead-end rate = queries
where the system returned nothing. Unsure answers count as not-yes and are also reported on their own,
as are frames nobody has judged yet.
"""
import argparse
import json
from pathlib import Path

from eval.tag_accuracy import wilson


def latest(*paths):
    """Newest answer per (query_id, product_id). Several files merge in the order given, later files win."""
    out = {}
    for path in paths:
        if Path(path).exists():
            for line in Path(path).read_text().splitlines():
                try:
                    d = json.loads(line)
                    out[(d["query_id"], d["product_id"])] = d["answer"]
                except (ValueError, KeyError):
                    continue
    return out


def score(key, answers):
    systems = sorted({s for q in key.values() for s in q["ranked"]})
    res = {}
    for sysname in systems:
        n_q = ok = dead = yes = ret = unsure = no = unjudged = 0
        for qid, q in key.items():
            top = q["ranked"].get(sysname, [])
            n_q += 1
            if not top:
                dead += 1
                continue
            a = [answers.get((qid, pid)) for pid in top]
            y = sum(x == "y" for x in a)
            yes += y
            ret += len(top)
            unsure += sum(x == "u" for x in a)
            no += sum(x == "n" for x in a)
            unjudged += sum(x is None for x in a)
            ok += y >= 4
        res[sysname] = {"queries": n_q, "success": f"{ok}/{n_q}", "success_ci": wilson(ok, n_q),
                        "precision_at_5": f"{yes}/{ret}", "precision_ci": wilson(yes, ret),
                        "dead_end": f"{dead}/{n_q}", "dead_end_ci": wilson(dead, n_q),
                        "yes": yes, "no": no, "unsure": unsure, "unjudged": unjudged}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/judging")
    ap.add_argument("--judgments", nargs="+", default=["data/judgments.jsonl"])
    a = ap.parse_args(argv)
    # pool_v2.key.json (written by eval.run --judging-v2) holds the full key after the second round
    v2 = Path(a.pool) / "pool_v2.key.json"
    key = json.loads((v2 if v2.exists() else Path(a.pool) / "pool.key.json").read_text())
    for name, r in score(key, latest(*a.judgments)).items():
        print(f"{name:8} success {r['success']} {r['success_ci']}  precision@5 {r['precision_at_5']} {r['precision_ci']}"
              f"  dead-end {r['dead_end']} {r['dead_end_ci']}  | yes {r['yes']} no {r['no']} unsure {r['unsure']}"
              f" unjudged {r['unjudged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
