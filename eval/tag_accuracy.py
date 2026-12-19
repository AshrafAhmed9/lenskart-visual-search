"""Score photo tags against the human labels, dev and test separately.

  uv run python -m eval.tag_accuracy [--tags-db data/app_tagged.db] [--labels data/labels.jsonl]

Per trait: right/total with a 95% Wilson interval, and the disagreeing product ids (ids only).
Left out, with counts: sample items with no human label, items with no photo tags, items the tagger says
are not a frame or sunglasses (item_type other than those at confidence >= 0.8, "excluded: not a frame"),
and per trait the labels that say "unsure" or "other" (the person could not tell).
Tune nothing on the test split.
"""
import argparse
import json
import math
import sqlite3
from pathlib import Path

from app import catalog
from app.sampling import pick_sample
from app.tagging import ENUMS

VALID_COLOURS = set(ENUMS["colour"]) - {"multi"}
NOT_FRAME_CONF = 0.8
BLEND_TAU = 0.2
SOURCES = "source LIKE 'vision%'"


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def read_labels(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        try:
            d = json.loads(line)
            out[d["product_id"]] = d
        except (ValueError, KeyError):
            continue
    return out


def tags_for(con, pid):
    t = {}
    for trait, value, conf, ev in con.execute(
            f"SELECT trait,value,confidence,evidence FROM tags WHERE product_id=? AND {SOURCES}", (pid,)):
        t[trait] = {"value": value, "confidence": conf, "evidence": json.loads(ev or "{}")}
    return t


def _shape(s):
    return None if s is None else str(s).replace(" ", "_")


def judge(trait, tag, lab):
    """-> True/False, or None when the label says unsure/other (not countable)."""
    if trait == "transparency":
        return tag["transparency"]["value"] == lab["transparency"]
    if trait == "colour":
        return tag["colour"]["value"] == lab["colour"]
    if trait == "colour_multi_aware":
        # Rule written after reading dev disagreements only: the label 'multi' means several colours on the
        # frame, which the tagger reports as a main colour plus a secondary one. Applied to dev and test alike.
        if lab["colour"] == "multi":
            sec = (tag.get("secondary_colour") or {}).get("value")
            main = tag["colour"]["value"]
            # a second colour only counts if it is a real colour that differs from the main one
            return main == "multi" or (sec in VALID_COLOURS and sec != main)
        return tag["colour"]["value"] == lab["colour"]
    if trait == "pastel":
        if lab["pastel"] == "unsure":
            return None
        return (float(tag["pastel"]["value"]) >= 0.5) == (lab["pastel"] == "yes")
    if trait == "shape":
        if lab["shape"] == "other":
            return None
        ok = {_shape(lab["shape"])} | ({_shape(lab["shape2"])} if lab.get("shape2") else set())
        return tag["shape"]["value"] in ok
    if trait == "shape_blend":
        # Two classes. Human gave a second shape: right if the model's second weight reaches BLEND_TAU and its top
        # two are that pair. Human gave none: right if the model's second weight is under BLEND_TAU.
        # BLEND_TAU = 0.2 is the best of the tried values on dev only (see the commit message); none was good.
        if lab["shape"] == "other" or lab.get("shape2") == "other":
            return None
        w = tag["shape"]["evidence"].get("merged_weights") or {}
        top = sorted(w, key=w.get, reverse=True)[:2]
        second = w[top[1]] if len(top) > 1 else 0.0
        if not lab.get("shape2"):
            return second < BLEND_TAU
        return second >= BLEND_TAU and set(top) == {_shape(lab["shape"]), _shape(lab["shape2"])}
    raise ValueError(trait)


TRAITS = ["transparency", "colour", "colour_multi_aware", "pastel", "shape", "shape_blend"]


def score(tags_db, labels_path, products_db=None):
    con = sqlite3.connect(tags_db)
    sample = pick_sample(catalog.load_products(products_db or tags_db))
    labels = read_labels(labels_path) if Path(labels_path).exists() else {}
    out = {}
    for split in ("dev", "test"):
        ids = [s["product_id"] for s in sample if s["split"] == split]
        res = {"sample": len(ids), "left_out": {"no_human_label": 0, "no_photo_tags": 0,
                                               "excluded: not a frame": []}, "traits": {}}
        usable = []
        for pid in ids:
            if pid not in labels:
                res["left_out"]["no_human_label"] += 1
                continue
            tag = tags_for(con, pid)
            if "shape" not in tag:
                res["left_out"]["no_photo_tags"] += 1
                continue
            it = tag.get("item_type")
            if it and it["value"] not in ("frame", "sunglasses") and (it["confidence"] or 0) >= NOT_FRAME_CONF:
                res["left_out"]["excluded: not a frame"].append(pid)
                res["left_out"].setdefault("model_decision", {})[pid] = {"item_type": it["value"],
                                                                        "confidence": round(it["confidence"], 2)}
                continue
            usable.append((pid, tag, labels[pid]))
        res["scored_items"] = len(usable)
        for tr in TRAITS:
            k, n, bad, unclear = 0, 0, [], 0
            for pid, tag, lab in usable:
                j = judge(tr, tag, lab)
                if j is None:
                    unclear += 1
                    continue
                n += 1
                k += j
                if not j:
                    bad.append(pid)
            res["traits"][tr] = {"right": f"{k}/{n}", "wilson95": wilson(k, n), "label_unclear_or_n_a": unclear,
                                 "disagreements": sorted(bad)}
        out[split] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags-db", default="data/app_tagged.db")
    ap.add_argument("--labels", default="data/labels.jsonl")
    ap.add_argument("--products-db", default="data/app.db")
    a = ap.parse_args(argv)
    res = score(a.tags_db, a.labels, a.products_db)
    for split, r in res.items():
        lo = r["left_out"]
        print(f"\n== {split}: {r['sample']} in sample, {r['scored_items']} scored. Left out: "
              f"{lo['no_human_label']} no human label, {lo['no_photo_tags']} no photo tags, "
              f"{len(lo['excluded: not a frame'])} excluded: not a frame, as decided by the model "
              f"(item_type at {NOT_FRAME_CONF}+) {lo.get('model_decision', {})}")
        for tr, v in r["traits"].items():
            ci = v["wilson95"]
            print(f"  {tr:13} {v['right']:>6}  95% CI {ci if ci else '-'}  unclear/n.a. {v['label_unclear_or_n_a']}"
                  f"  disagree: {', '.join(v['disagreements']) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
