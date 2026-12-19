"""All-catalogue stress evaluation for constrained cheaper alternatives.

Run against a disposable copy of the tagged catalogue:
  uv run python -m eval.alternatives --db /tmp/app_tagged-copy.db

No labels, votes, stock claims, or model calls are used. The evaluator preloads one
snapshot, then calls the same selection function as the HTTP endpoint for every
eligible anchor.
"""
import argparse
import json
import statistics
import sqlite3
from pathlib import Path

from app.alternatives import (AlternativesRequest, _hidden_item, _lock_value,
                              select_alternatives)
from app import graph


def evaluate(db_path: str) -> dict:
    con = sqlite3.connect(db_path, timeout=30)
    con.row_factory = sqlite3.Row
    cols = [r[1] for r in con.execute("PRAGMA table_info(products)")]
    rows = [dict(zip(cols, tuple(r))) for r in con.execute("SELECT * FROM products ORDER BY product_id")]
    rows_by_id = {r["product_id"]: r for r in rows}
    traits = graph.all_effective_traits(con)
    eligible = [r for r in rows if r.get("front_path") and Path(r["front_path"]).is_file()
                and r.get("price") is not None and traits.get(r["product_id"], {}).get("shape", {}).get("value")
                and traits.get(r["product_id"], {}).get("kind", {}).get("value")
                and not _hidden_item(con, r["product_id"], traits.get(r["product_id"], {}))]
    summary = {"eligible_anchors": len(eligible), "exact_anchor_count": 0,
               "strictly_cheaper_exact": 0, "one_concession": {"target_price": 0,
                   "colour": 0, "material": 0, "rim": 0}, "unavailable": 0,
               "one_or_more_strict_concessions": 0, "target_increase_anchors": 0,
               "attribute_relaxation_anchors": 0,
               "silent_violations": 0, "checked_exact_items": 0, "checked_tradeoff_items": 0}
    exact_best_savings, concession_savings = [], []
    for anchor_row in eligible:
        pid = anchor_row["product_id"]
        anchor_traits = traits[pid]
        locks = [field for field in ("colour", "material", "rim")
                 if _lock_value(field, anchor_traits, anchor_row) is not None]
        price = float(anchor_row["price"])
        goal = round(price * 0.8, 2)
        out = select_alternatives(AlternativesRequest(product_id=pid, change="cheaper", locks=locks,
                                                      target_price=goal), con, rows, traits)
        exact, near = out["results"], out["tradeoffs"]
        summary["exact_anchor_count"] += bool(exact)
        summary["strictly_cheaper_exact"] += bool(exact and any(float(x["price"]) < price for x in exact))
        if exact:
            exact_best_savings.append(price - float(exact[0]["price"]))

        near_by_type = {x["relax"]: x for x in near}
        for key in summary["one_concession"]:
            summary["one_concession"][key] += key in near_by_type
        summary["one_or_more_strict_concessions"] += any(k in near_by_type for k in ("target_price", "colour", "material", "rim"))
        summary["target_increase_anchors"] += "target_price" in near_by_type
        summary["attribute_relaxation_anchors"] += any(k in near_by_type for k in ("colour", "material", "rim"))
        if not exact and not any(k in near_by_type for k in ("target_price", "colour", "material", "rim")):
            summary["unavailable"] += 1
        for key in ("target_price", "colour", "material", "rim"):
            item = near_by_type.get(key)
            if item:
                concession_savings.append(price - float(item["price"]))

        def hard_ok(item):
            t = traits[item["product_id"]]
            row = next(r for r in rows if r["product_id"] == item["product_id"])
            return (item["product_id"] != pid and t.get("shape", {}).get("value") == anchor_traits["shape"]["value"]
                    and t.get("kind", {}).get("value") == anchor_traits["kind"]["value"]
                    and (not anchor_traits.get("size", {}).get("value")
                         or t.get("size", {}).get("value") == anchor_traits["size"]["value"])
                    and row.get("front_path") and Path(row["front_path"]).is_file()
                    and float(item["price"]) < price)

        for item in exact:
            summary["checked_exact_items"] += 1
            good = hard_ok(item) and float(item["price"]) <= goal
            good = good and all(_lock_value(f, traits[item["product_id"]], rows_by_id[item["product_id"]])
                                == _lock_value(f, anchor_traits, anchor_row)
                                and _lock_value(f, anchor_traits, anchor_row) is not None for f in locks)
            if not good:
                summary["silent_violations"] += 1
        for item in near:
            summary["checked_tradeoff_items"] += 1
            relax = item["relax"]
            if relax == "cheaper":
                good = (item["product_id"] == pid and float(item["price"]) == price
                        and item.get("explanation") and (not anchor_traits.get("size", {}).get("value")
                             or item["size_band"] == anchor_traits["size"]["value"]))
            else:
                good = hard_ok(item)
                for field in locks:
                    same = (_lock_value(field, traits[item["product_id"]], rows_by_id[item["product_id"]])
                            == _lock_value(field, anchor_traits, anchor_row)
                            and _lock_value(field, anchor_traits, anchor_row) is not None)
                    if field == relax:
                        good = good and not same and _lock_value(field, traits[item["product_id"]],
                                                                  rows_by_id[item["product_id"]]) is not None
                    else:
                        good = good and same
                if relax == "target_price":
                    good = good and float(item["price"]) > goal
                else:
                    good = good and float(item["price"]) <= goal
            if not good:
                summary["silent_violations"] += 1

    summary["median_exact_saving"] = round(statistics.median(exact_best_savings), 2) if exact_best_savings else None
    summary["median_one_concession_saving"] = round(statistics.median(concession_savings), 2) if concession_savings else None
    con.close()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="path to disposable catalogue copy")
    print(json.dumps(evaluate(parser.parse_args().db), indent=2))
