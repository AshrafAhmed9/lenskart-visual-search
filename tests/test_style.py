import sqlite3
import time

import pytest

from app import llm as llm_mod, parse, tagging
from app.search import Engine
from tests.test_search import make_db


def view(trans="opaque", shape="rectangle", kind="frame_alone", style=("bold",), occ=("party",), item="frame"):
    w = {s: 0.0 for s in tagging.SHAPES}
    w[shape] = 1.0
    v = {t: {"value": {"transparency": trans, "colour": "red", "secondary_colour": "none", "finish": "glossy",
                       "bridge": "other", "rim": "full", "thickness": "medium"}[t], "confidence": 0.8}
         for t in tagging.CATEGORICAL}
    v.update(pastel={"value": 0.1, "confidence": 0.8}, shape={"weights": w, "confidence": 0.8},
             decoration={"value": "studs", "confidence": 0.7}, style={"values": list(style), "confidence": 0.7},
             occasion={"values": list(occ), "confidence": 0.7}, photo_kind=kind,
             item_type={"value": item, "confidence": 0.95})
    return v


def test_validate_caps_lists_and_drops_unknown_words():
    raw = view(style=("bold", "bold", "retro", "playful", "elegant", "nonsense"))
    clean = tagging.validate_view(raw)
    assert clean["style"]["values"] == ["bold", "retro", "playful"]
    raw["decoration"]["value"] = "sparkles"
    assert tagging.validate_view(raw) is None


def test_worn_side_does_not_override_front_for_shape_and_transparency():
    front = tagging.validate_view(view(trans="transparent", shape="round"))
    side = tagging.validate_view(view(trans="opaque", shape="square", kind="worn_by_person"))
    rows = tagging.merge_frame(front, side, None)
    assert rows["transparency"]["value"] == "transparent"
    assert rows["transparency"]["needs_review"]  # 0.68 is under the 0.75 review line, but not because of disagreement
    assert rows["transparency"]["evidence"]["rule"] == "front_only_side_view_limited"
    assert rows["transparency"]["confidence"] == pytest.approx(0.8 * 0.85, abs=0.01)
    assert rows["shape"]["value"] == "round" and not rows["shape"]["needs_review"]
    assert rows["shape"]["evidence"]["rule"] == "front_only_side_view_limited"
    plain = tagging.merge_frame(front, tagging.validate_view(view(trans="opaque", shape="square")), None)
    assert plain["transparency"]["needs_review"] and plain["shape"]["needs_review"]  # real disagreement


def test_case_as_second_photo_is_ignored_and_item_type_kept():
    front = tagging.validate_view(view(item="lens_case"))
    side = tagging.validate_view(view(kind="no_frame_visible", trans="transparent"))
    rows = tagging.merge_frame(front, side, None)
    assert rows["transparency"]["value"] == "opaque"
    assert rows["item_type"]["value"] == "lens_case" and rows["item_type"]["needs_review"]
    assert "person" not in str(rows).lower()


def test_style_and_occasion_merge_marked_as_opinion():
    a = tagging.validate_view(view(style=("bold", "retro")))
    b = tagging.validate_view(view(style=("bold",)))
    rows = tagging.merge_frame(a, b, None)
    assert rows["style"]["value"].split(",")[0] == "bold"
    assert rows["style"]["confidence"] <= 0.8 and rows["style"]["evidence"]["opinion"] is True


def test_parser_maps_words_to_prefer_only():
    for q, want in [("frames for a party", ("occasion", "party")), ("office frames", ("occasion", "office")),
                    ("shaadi ke liye", ("occasion", "wedding")), ("wedding glasses", ("occasion", "wedding")),
                    ("funky frames", ("style", "playful")), ("sober frames", ("style", "minimal")),
                    ("professional look", ("style", "professional"))]:
        p = parse.parse(q, use_cache=False)
        assert any(c["field"] == want[0] and want[1] in c["values"] for c in p["prefer"]), q
        assert not any(c["field"] in ("style", "occasion") for c in p["must"] + p["avoid"]), q


def test_llm_parser_forces_style_to_prefer():
    out, _ = parse._clean_llm({"conditions": [{"op": "must", "field": "occasion", "values": ["party"]},
                                              {"op": "avoid", "field": "style", "values": ["bold"]}],
                               "face_shape": None})
    assert out["prefer"] == [{"field": "occasion", "values": ["party"]}] and not out["must"] and not out["avoid"]


@pytest.fixture
def tagged(tmp_path):
    db = make_db(tmp_path)
    con = sqlite3.connect(db)
    store = tagging.Store(db)
    for pid, party, item in (("P0000", True, "frame"), ("P0001", False, "frame"), ("P0002", True, "lens_case")):
        f = tagging.validate_view(view(style=("bold",) if party else ("minimal",), occ=("party",) if party else ("office",),
                                       item=item))
        rows = tagging.merge_frame(f, f, None)
        for r in rows.values():
            r["model"] = "m"
        store.save_tags(pid, rows, "h")
    con.close()
    return db


def test_party_query_ranks_tagged_party_frame_with_suggestion_and_hides_sure_non_eyewear_and_flags_doubtful(tagged):
    eng = Engine(tagged)
    r = eng.search("frames for a party", trace_on=False)
    ids = [c["product_id"] for c in r["results"]]
    assert ids[0] == "P0000" and "P0002" not in ids  # a 0.95-sure lens case is hidden from shoppers
    from app import ops
    con = sqlite3.connect(tagged)
    q = ops._catalogue_flags(con)
    assert [f["product_id"] for f in q] == ["P0002"] and q[0]["item_type"] == "lens_case" and not q[0]["unhidden"]
    # a reviewer shows it again: it returns to results, still carrying the warning
    con.execute("INSERT INTO item_unhidden VALUES ('P0002', 0)")
    con.commit()
    r2 = Engine(tagged).search("frames for a party", trace_on=False)
    flagged = next(c for c in r2["results"] if c["product_id"] == "P0002")
    assert any("flagged: may not be a frame" in w for w in flagged["warnings"])
    # a doubtful call (0.7) is never hidden, only flagged
    con.execute("DELETE FROM item_unhidden")
    con.execute("UPDATE tags SET confidence=0.7 WHERE product_id='P0002' AND trait='item_type'")
    con.commit()
    r3 = Engine(tagged).search("frames for a party", trace_on=False)
    assert "P0002" in [c["product_id"] for c in r3["results"]]
    why = " ".join(r["results"][0]["why"])
    assert "Suggestion, party:" in why and "confidence" in why and "bold" in why
    assert r["parsed"]["must"] == []


def test_model_unavailable_when_aws_session_missing(monkeypatch, tmp_path):
    dbp = str(tmp_path / 'u.db')
    monkeypatch.setenv("AWS_PROFILE_NAME", "no-such-profile-xyz")
    with pytest.raises(llm_mod.ModelUnavailable):
        llm_mod.ensure_available(llm_mod.BedrockLLM(dbp))
    from app import deadends
    with pytest.raises(llm_mod.ModelUnavailable):
        monkeypatch.setenv("LLM_PROVIDER", "bedrock")
        deadends.make_llm(dbp, "r", live=True)
