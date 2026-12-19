import json
import sqlite3

from eval import tag_accuracy as ta


def mk_tags(path, frames):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE tags (product_id TEXT, trait TEXT, value TEXT, confidence REAL, source TEXT, "
                "evidence TEXT, model TEXT, image_hash TEXT, needs_review INTEGER, created_at REAL)")
    for pid, f in frames.items():
        for trait, (v, c, ev) in f.items():
            con.execute("INSERT INTO tags VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (pid, trait, v, c, "vision_two_view", json.dumps(ev), "m", "h", 0, 0))
    con.commit()
    con.close()


def frame(trans="opaque", colour="black", pastel="0.1", shape="round", item=("frame", 0.95)):
    return {"transparency": (trans, .9, {}), "colour": (colour, .9, {}), "secondary_colour": ("red" if colour == "brown" else "none", .8, {}), "pastel": (pastel, .8, {}),
            "shape": (shape, .8, {"merged_weights": {shape: .6, "square": .3, "oval": .1}}),
            "item_type": (item[0], item[1], {})}


def test_scores_splits_exclusions_and_wilson(tmp_path, monkeypatch):
    sample = [{"product_id": f"P{i}", "split": "dev" if i < 4 else "test"} for i in range(8)]
    monkeypatch.setattr(ta, "pick_sample", lambda prods: sample)
    monkeypatch.setattr(ta.catalog, "load_products", lambda db: [])
    db = str(tmp_path / "t.db")
    mk_tags(db, {"P0": frame(), "P1": frame(trans="transparent"), "P2": frame(item=("lens_case", 0.9)),
                 "P3": frame(), "P4": frame(shape="cat_eye"), "P5": frame(), "P6": frame(item=("lens_case", 0.5))})
    lab = lambda pid, **k: {"product_id": pid, **{"transparency": "opaque", "colour": "black", "pastel": "no",  # noqa
                                                  "shape": "round", "shape2": None, **k}}
    rows = [lab("P0"), lab("P1"), lab("P2", shape="rectangle"), lab("P4", shape="cat eye", shape2="square"),
            lab("P5", pastel="unsure"), lab("P6", transparency="transparent")]  # P3, P7 unlabelled
    lp = tmp_path / "l.jsonl"
    lp.write_text("\n".join(json.dumps(r) for r in rows))
    r = ta.score(db, str(lp))
    dev, test = r["dev"], r["test"]
    assert dev["left_out"]["no_human_label"] == 1  # P3
    assert dev["left_out"]["excluded: not a frame"] == ["P2"]
    assert dev["traits"]["transparency"]["right"] == "1/2" and dev["traits"]["transparency"]["disagreements"] == ["P1"]
    assert test["left_out"]["no_human_label"] == 1 and test["left_out"]["no_photo_tags"] == 0  # P7 has no label
    assert test["traits"]["pastel"]["label_unclear_or_n_a"] == 1
    assert test["traits"]["shape"]["right"] == "3/3"
    assert "P4" not in test["traits"]["shape_blend"]["disagreements"]  # top two weights are the labelled pair
    assert "P5" in test["traits"]["shape_blend"]["disagreements"]  # no second shape labelled, model gives 0.3
    multi = ta.judge("colour_multi_aware", tags := {"colour": {"value": "brown"}, "secondary_colour": {"value": "red"}},
                     {"colour": "multi"})
    assert multi is True and ta.judge("colour", tags, {"colour": "multi"}) is False
    lo, hi = ta.wilson(8, 10)
    assert 0.48 < lo < 0.5 and 0.94 < hi < 0.95
