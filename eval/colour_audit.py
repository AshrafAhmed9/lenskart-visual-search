"""Read-only colour/avoidance audit. Run against an isolated tagged DB copy.

    uv run python -m eval.colour_audit --db /tmp/tagged-copy.db

It measures search invariants and candidate uncertainty. It does not call models or
write to the database. It cannot establish independent visual truth; the stored
photo answers and pixel checks are system evidence, not human labels.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from app import graph, rank
from app.parse import VALUES
from app.search import Engine
from app.verify import matches

ROOT = Path(__file__).resolve().parent.parent


def _photo_backed(row: dict) -> bool:
    return all(row.get(f"{view}_path") and (Path(row[f"{view}_path"]) if Path(row[f"{view}_path"]).is_absolute()
                                             else ROOT / row[f"{view}_path"]).is_file()
               for view in ("front", "side"))


def audit(db_path: str) -> dict:
    path = Path(db_path).resolve()
    uri = path.as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        # Borrowing a read-only connection avoids Engine's graph/index startup writes.
        engine = Engine(db_path=str(path), con=con)
        ix = engine.index
        photo_ids = {row["product_id"] for row in ix.rows if _photo_backed(row)}
        colours = [c for c in VALUES["colour"] if c != "clear"]
        exact_cards = disputed_exact = verifier_failures = avoid_leaks = 0
        name_mismatch_exact = photo_alt_disagreement_exact = 0
        multi_colour_candidate_pairs = multi_colour_suppressed_pairs = 0
        per_colour = {}

        for colour in colours:
            search = engine.search(f"{colour} frames", k=10, trace_on=False)
            must = [c for c in search["parsed"]["must"] if c["field"] == "colour"]
            cards = [card for card in search["results"] if card["product_id"] in photo_ids]
            exact = [card for card in cards if not card.get("close_match") and not search.get("relaxed")]
            exact_cards += len(exact)
            bad_verify = bad_disputed = bad_name = alt_disagreement = 0
            if must:
                cond = must[0]
                for card in exact:
                    fr = ix.frame(ix.pos[card["product_id"]])
                    if not matches(fr, cond):
                        bad_verify += 1
                    if fr.get("colour_disputed"):
                        bad_disputed += 1
                    named = rank._named_colours(fr["row"].get("name"))
                    main = graph.norm_catalogue("colour", fr["traits"].get("colour", {}).get("value"))
                    if named and main not in named and colour in named:
                        bad_name += 1
                    alt = graph.norm_catalogue("colour", ((fr["traits"].get("colour") or {}).get("photo_alt") or {}).get("value"))
                    if alt and main and alt != main and colour in {alt, main}:
                        alt_disagreement += 1
            verifier_failures += bad_verify
            disputed_exact += bad_disputed
            name_mismatch_exact += bad_name
            photo_alt_disagreement_exact += alt_disagreement

            raw_multi = 0
            suppressed = 0
            for i, row in enumerate(ix.rows):
                if row["product_id"] not in photo_ids:
                    continue
                try:
                    catalog_colours = {graph.norm_catalogue("colour", c)
                                       for c in json.loads(row.get("colors") or "[]")}
                except (TypeError, ValueError):
                    catalog_colours = set()
                if colour in catalog_colours and len(catalog_colours) > 1:
                    raw_multi += 1
                    if colour not in ix.colourset[i]:
                        suppressed += 1
            multi_colour_candidate_pairs += raw_multi
            multi_colour_suppressed_pairs += suppressed

            avoid = engine.search(f"frames not {colour}", k=10, trace_on=False)
            avoid_cond = next((c for c in avoid["parsed"]["avoid"] if c["field"] == "colour"), None)
            leaks = 0
            if avoid_cond:
                for card in avoid["results"]:
                    if card["product_id"] not in photo_ids:
                        continue
                    fr = ix.frame(ix.pos[card["product_id"]])
                    leaks += int(matches(fr, avoid_cond, conservative=True))
            avoid_leaks += leaks
            per_colour[colour] = {"exact_photo_backed": len(exact), "avoid_photo_backed": len(avoid["results"]),
                                  "avoid_leaks": leaks, "multi_colour_catalog_candidates": raw_multi,
                                  "multi_colour_suppressed": suppressed}

        disputed = sum(bool(ix.colour_disputed[i]) for i, row in enumerate(ix.rows)
                       if row["product_id"] in photo_ids)
        abstentions = sum(not ix.colourset[i] for i, row in enumerate(ix.rows)
                          if row["product_id"] in photo_ids)
        return {"database": str(path), "photo_backed_products": len(photo_ids),
                "colour_queries": len(colours), "exact_photo_backed_cards": exact_cards,
                "invariant_failures": {"verifier_colour_mismatches": verifier_failures,
                                       "disputed_primary_in_exact": disputed_exact,
                                       "named_conflict_in_exact": name_mismatch_exact,
                                       "avoided_colour_leaks": avoid_leaks},
                "candidate_uncertainty": {"disputed_primary_abstentions": disputed,
                                          "no_safe_primary_colour": abstentions,
                                          "low_confidence_photo_alt_disagreements_in_exact": photo_alt_disagreement_exact,
                                          "catalogue_multicolour_candidate_pairs": multi_colour_candidate_pairs,
                                          "catalogue_multicolour_suppressed_pairs": multi_colour_suppressed_pairs},
                "independent_visual_truth": "not measured; photo-model answers/pixel heuristics are not human labels",
                "per_colour": per_colour}
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="isolated tagged DB copy; opened read-only")
    args = parser.parse_args()
    print(json.dumps(audit(args.db), indent=2))


if __name__ == "__main__":
    main()
