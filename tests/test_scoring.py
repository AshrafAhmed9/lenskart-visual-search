import json
from pathlib import Path

from eval.baselines import FilterSearch, KeywordSearch, parse
from eval.core import SearchResult, is_scorable, qualifies, score_query
from eval.run import bootstrap, load_queries


def prod(i, color="black", shape="round", **kw):
    return {"product_id": i, "colors": [color], "shape": shape, "price": 500.0, "gender": "men",
            "kind": "eyeframe", "material": "acetate", "material_group": "acetate",
            "size_group": "medium", "name": f"{color} {shape}", "brand": "b", "color_raw": color,
            "material_raw": "Acetate", "shape_raw": shape, "rim_raw": "Full Rim",
            "size_raw": "Medium", "collection": "", "model_name": "", **kw}


Q = {"must": [{"field": "color", "values": ["red"]}], "avoid": []}


def world(n_red):
    return [prod(f"r{i}", "red") for i in range(n_red)] + [prod(f"b{i}", "black") for i in range(10)]


def test_four_of_five_passes_three_fails():
    w = world(10)
    ok = score_query(Q, SearchResult(["r0", "r1", "r2", "r3", "b0"]), w)
    bad = score_query(Q, SearchResult(["r0", "r1", "r2", "b0", "b1"]), w)
    assert ok["success"] and ok["hits"] == 4
    assert not bad["success"]


def test_fewer_than_five_qualify_needs_all_returned_to_qualify():
    w = world(2)
    assert score_query(Q, SearchResult(["r0", "r1"]), w)["success"]
    assert not score_query(Q, SearchResult(["r0", "r1", "b0"]), w)["success"]
    assert not score_query(Q, SearchResult.none(), w)["success"]


def test_impossible_needs_no_match():
    w = world(0)
    assert score_query(Q, SearchResult.none(), w)["success"]
    assert not score_query(Q, SearchResult(["b0"]), w)["success"]


def test_no_match_on_possible_query_fails():
    assert not score_query(Q, SearchResult.none(), world(10))["success"]


def test_visual_conditions_unscored_and_avoid_semantics():
    visual = {"must": [{"field": "pastel", "values": ["yes"]}], "avoid": []}
    assert not is_scorable(visual)
    assert score_query(visual, SearchResult(["r0"]), world(3)) is None
    # unknown value never violates an avoid
    p = prod("x", "red")
    p["colors"] = []
    assert qualifies(p, [], [{"field": "color", "values": ["black"]}])


def test_queries_file_is_public_safe_and_complete():
    qs = load_queries()
    assert len(qs) == 29
    raw = (Path(__file__).parent.parent / "eval/queries.jsonl").read_text()
    assert "SYN-" not in raw
    cats = {q["category"] for q in qs}
    assert {"colour", "transparency", "pastel", "in_between_shape", "size", "negation",
            "hinglish", "typo", "impossible", "style"} <= cats
    assert all(not is_scorable(q) for q in qs if q["category"] == "style")  # judged blind only
    assert {q["split"] for q in qs} <= {"dev", "test"}


def test_filter_baseline_negation_hinglish_typo_nomatch():
    w = [prod("a", "black", "rectangle"), prod("b", "blue", "rectangle"),
         prod("c", "gold", "round", material="titanium", material_group="metal", size_group="small")]
    f = FilterSearch(w)
    assert f.search("not black rectangle").ids == ["b"]
    assert f.search("neela rectangle chashma").ids == ["b"]
    assert f.search("kala nahi rectangle").ids == ["b"]
    assert f.search("blak rectngle glases").ids == ["a"]
    assert f.search("titanium aviator under 300 rupees").no_match
    assert f.search("asdf qwer").no_match
    pos, neg, _ = parse("not black, thin metal, small face")
    assert neg["color"] == {"black"} and pos["material_group"] == {"metal"} and pos["size_group"] == {"small"}


def test_keyword_baseline_ranks_and_no_match():
    k = KeywordSearch([prod("a", "black"), prod("b", "red")])
    assert k.search("red").ids[0] == "b"
    assert k.search("zzzz").no_match


def test_bootstrap_interval_contains_estimate():
    rows = [{"success": i % 2 == 0, "hits": 0, "returned": 0} for i in range(20)]
    lo, hi = bootstrap(rows, lambda r: sum(x["success"] for x in r) / len(r))
    assert lo <= 0.5 <= hi


def test_human_judge_counts_unlabelled_as_unjudged_and_skips_style():
    from eval.run import human_judge
    q = {"category": "transparency", "must": [{"field": "transparency", "values": ["transparent"]}], "avoid": []}
    labels = {"a": {"transparency": "transparent", "colour": "clear", "pastel": "no", "shape": "round"},
              "b": {"transparency": "opaque", "colour": "black", "pastel": "no", "shape": "round"}}
    assert human_judge(q, ["a", "b", "c"], labels) == {"judged": 2, "hits": 1, "unjudged": 1}
    assert human_judge({**q, "category": "style"}, ["a"], labels) is None
    assert human_judge(q, ["a"], {}) is None
